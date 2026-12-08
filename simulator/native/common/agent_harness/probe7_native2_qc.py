"""Read-only native motion, load and eight-stream qualification of new trials."""
import hashlib
import json
import math
from pathlib import Path
import zipfile
import numpy as np


def signals(seal):
    from PIL import Image
    import cv2
    checks={};metrics={};flows={}
    for role,key in [('raw_path','raw_sha256'),('path','sensor_sha256')]:
        p=Path(seal[role])
        with zipfile.ZipFile(p) as z:checks[role+'_CRC']=z.testzip() is None
        checks[role+'_SHA']=hashlib.sha256(p.read_bytes()).hexdigest()==seal[key]
    with np.load(seal['raw_path'],allow_pickle=False) as raw,np.load(seal['path'],allow_pickle=False) as compact:
        ids=np.asarray(seal['selected_raw_indices']);checks['24_distinct_frames']=len(ids)==24 and len(set(ids.tolist()))==24 and (np.diff(ids)>0).all()
        checks['real_clock']=bool((np.diff(raw['step'])>0).all() and np.allclose(np.diff(raw['step'])/120,np.diff(raw['time_s']),rtol=0,atol=1e-9))
        gaps=np.diff(raw['step'])
        checks['real_20Hz_cadence']=bool(len(gaps)>1 and (gaps[:-1]==6).all() and 0<gaps[-1]<=6)
        checks['native_FEM_clock']=np.array_equal(np.diff(raw['step']),np.diff(raw['native_FEM_frame']))
        parity=[]
        for k in compact.files:
            a=compact[k]
            if k.startswith('camera_') or k.endswith('_rgb'):
                parity.append(np.array_equal(a,np.stack([np.asarray(Image.fromarray(f).resize((128,128),Image.Resampling.BILINEAR)) for f in raw[k][ids]])))
                changed=float(np.mean(np.abs(np.diff(a.astype(float),axis=0))))
                valid=a.shape==(24,128,128,3) and a.dtype==np.uint8 and changed>0 and a.std()>0
                metrics[k]=dict(shape=list(a.shape),valid=bool(valid),temporal_change=changed)
                gray=[cv2.cvtColor(f,cv2.COLOR_RGB2GRAY) for f in a]
                flow=np.stack([cv2.calcOpticalFlowFarneback(x,y,None,.5,3,15,3,5,1.2,0) for x,y in zip(gray,gray[1:])])
                flows[k]=dict(finite=bool(np.isfinite(flow).all()),max_abs_px=float(np.abs(flow).max()),rms_px=float(np.sqrt(np.mean(flow**2))))
            elif k.endswith('_marker'):
                parity.append(np.array_equal(a,raw[k][ids]));d=a[:,1]-a[0,1]
                metrics[k]=dict(shape=list(a.shape),valid=bool(a.shape==(24,2,64,2) and np.isfinite(a).all() and np.abs(d).max()>0),max_displacement_px=float(np.abs(d).max()))
            elif k.endswith('_depth'):
                parity.append(np.array_equal(a,raw[k][ids]));changed=float(np.mean(np.abs(np.diff(a.astype(float),axis=0))))
                metrics[k]=dict(shape=list(a.shape),valid=bool(len(a)==24 and np.isfinite(a).all() and changed>0),
                                temporal_change_mm=changed,range_mm=[float(a.min()),float(a.max())],unit='mm')
        checks['eight_native_channels']=len(metrics)==8 and all(m['valid'] for m in metrics.values())
        checks['raw_compact_identity']=bool(parity and all(parity))
        checks['four_real_flows']=len(flows)==4 and all(f['finite'] and f['max_abs_px']>0 for f in flows.values())
        checks['no_privileged_arrays']=not {'mass_kg','track_friction','object_pose','force','labels','joint_pos'}.intersection(raw.files)
    checks={k:bool(v) for k,v in checks.items()}
    return dict(passed=all(checks.values()),checks=checks,channels=metrics,flow=flows,raw_frames=seal['source_frame_count'])


def inspect(directory):
    directory=Path(directory);r=json.loads((directory/'probe7-result.json').read_text())
    c=json.loads(Path('/harness-code/configs/probe7-native-v2.json').read_text())
    rows=[json.loads(line) for line in (directory/'probe-native-readback.jsonl').read_text().splitlines()]
    robot=json.loads((directory/'v3-effective-robot.json').read_text());ground=r['public_fixture']['ground_m']
    checks=dict(complete=r['state']=='complete',no_main=r['main_executed'] is False,no_predictor=r['predictor_used'] is False,
        new_recipe=r.get('legacy_recipe_executed') is False,native_clock_untouched=r.get('native_capture_clock_untouched') is True,
        common_dynamic_robot=robot['dynamic_arm'] and robot['dynamic_fingers'],zero_state_writes=robot['robot_state_write_attempts']==0,
        continuous_robot_clock=bool(rows) and all(b['step']==a['step']+1 for a,b in zip(rows,rows[1:])),
        all_required_atoms=set(r['windows'])==set(c['tasks'][r['task']]),
        stable_bilateral_grasps=len(r.get('grasp_audits',[]))==len(c['tasks'][r['task']]) and all(a.get('force_ready') for a in r.get('grasp_audits',[])))
    windows={};physics={}
    for atom,seal in r['windows'].items():
        windows[atom]=signals(seal);data=[a for a in rows if a['atom']==atom]
        def phase(name):return [a for a in data if a['phase']==name]
        contact=lambda a:bool(a and np.mean([min(x['normal_N'])>.05 for x in a])>=.95)
        if atom=='mass':
            p=phase('hold');tail=[a for a in p if p[-1]['time_s']-a['time_s']<=.2] if p else []
            mass=r['private_native_property_readback'].get('mass_kg')
            support=float(np.mean([a['support_N'] for a in tail])) if tail else float('inf')
            error=abs(support-mass*9.81)/(mass*9.81) if mass else float('inf')
            clearance=min((a['private_evaluator']['object_min_z_m']-ground for a in tail),default=-1.)
            speed=max((a['private_evaluator']['object_speed_m_s'] for a in tail),default=float('inf'))
            physics[atom]=dict(passed=bool(tail and clearance>=.025 and contact(tail) and error<=.2 and speed<=.015),
                clearance_m=clearance,support_N=support,weight_error=error,speed_m_s=speed,
                loaded_motion_contact={k:contact(phase(k)) for k in ['lift','raise','lower']})
            physics[atom]['passed'] &= all(physics[atom]['loaded_motion_contact'].values())
        elif atom=='friction':
            values={}
            finger_probe=bool(r['task']=='inhand' and c.get('task_overrides',{}).get('inhand',{}).get('friction',{}).get('information_gate'))
            ratios=[];relative_slip=[]
            for name,sign in [('forward',1),('return',-1)]:
                p=phase(name);dx=(p[-1]['private_evaluator']['object_position_m'][0]-p[0]['private_evaluator']['object_position_m'][0]) if p else 0.
                clearance=[a['private_evaluator']['object_min_z_m']-ground for a in p]
                values[name]=dict(dx_m=dx,bilateral_fraction=float(np.mean([min(a['normal_N'])>.05 for a in p])) if p else 0.,
                    passed=bool(p and .020<=sign*dx<=.030 and contact(p) and min(clearance)>-.002 and max(clearance)<.004))
                if finger_probe and p:
                    eef_dx=p[-1]['tcp_wxyz'][0]-p[0]['tcp_wxyz'][0]
                    eef_delta=np.asarray(p[-1]['tcp_wxyz'][:3])-p[0]['tcp_wxyz'][:3]
                    object_delta=np.asarray(p[-1]['private_evaluator']['object_position_m'])-p[0]['private_evaluator']['object_position_m']
                    slip=float(np.linalg.norm(eef_delta-object_delta));relative_slip.append(slip)
                    values[name].update(EEF_dx_m=eef_dx,relative_slip_m=slip,
                        passed=bool(.020<=sign*eef_dx<=.030 and contact(p) and min(clearance)>-.002 and max(clearance)<.004))
                    for a in p:
                        ratios.extend(math.sqrt(max(0.,v*v-n*n))/max(n,1e-9) for n,v in zip(a['normal_N'],a['force_norm_N']))
            physics[atom]=dict(passed=all(v['passed'] for v in values.values()),phases=values)
            if finger_probe:
                mu=r['private_native_property_readback']['finger_object_friction']
                fraction=float(np.mean(np.asarray(ratios)>=.8*mu)) if ratios else 0.
                threshold=c['task_overrides']['inhand']['friction'].get('minimum_relative_slip_m',.002)
                information=bool(relative_slip and max(relative_slip)>=threshold and fraction>=.05)
                physics[atom].update(finger_slip_information=information,friction_utilization_fraction=fraction,
                    max_tangential_to_normal=max(ratios,default=0.),unknown_mu_used_by_controller=False)
                physics[atom]['passed'] &= information
        elif atom=='com':
            baseline=phase('baseline');z=baseline[0]['private_evaluator']['object_position_m'][2] if baseline else 0.
            values={}
            response_reference=bool(r['task']=='inhand' and c.get('task_overrides',{}).get('inhand',{}).get('com',{}).get('return_semantics'))
            loaded=phase('lift');reference=math.degrees(loaded[-1]['private_evaluator']['object_pitch_rad']) if loaded else 0.
            neg=phase('pitch_negative');negative=math.degrees(neg[-1]['private_evaluator']['object_pitch_rad']) if neg else 0.
            for name in ['pitch_positive','pitch_negative','return_level']:
                p=phase(name);angle=math.degrees(p[-1]['private_evaluator']['object_pitch_rad']) if p else float('inf')
                lift=min((a['private_evaluator']['object_position_m'][2]-z for a in p),default=0.)
                orientation=(angle>=3.5 if name=='pitch_positive' else angle<=-3.5 if name=='pitch_negative' else abs(angle)<=1.)
                if response_reference:
                    if name=='return_level':
                        from .geometry import pose_error
                        error=pose_error(p[-1]['tcp_wxyz'],loaded[-1]['tcp_wxyz']) if p and loaded else (float('inf'),float('inf'))
                        orientation=error[0]<=.0015 and error[1]<=math.radians(1.) and angle-negative>=3.5
                    else:orientation=(angle-reference>=3.5 if name=='pitch_positive' else angle-reference<=-3.5)
                values[name]=dict(angle_deg=angle,lift_m=lift,passed=bool(p and lift>=.045 and contact(p) and orientation))
                if response_reference:values[name].update(loaded_reference_angle_deg=reference,relative_angle_deg=angle-reference,
                    object_level_not_used_as_controller_feedback=True)
            physics[atom]=dict(passed=all(v['passed'] for v in values.values()),phases=values)
            if response_reference:physics[atom].update(return_recovery_deg=values['return_level']['angle_deg']-negative,
                reference='Loaded object response; return command is checked on actual EEF pose')
        else:
            p=phase('excitation');tail=phase('recovery');zero=r.get('measured_shaft_zero_rad',0.)
            angles=[a['private_evaluator']['rotor_angle_rad']-zero for a in p]
            min_angle,max_angle=(math.degrees(min(angles)),math.degrees(max(angles))) if angles else (0.,0.)
            returned=bool(tail and abs(tail[-1]['private_evaluator']['rotor_angle_rad']-zero)<=math.radians(2.) and abs(tail[-1]['private_evaluator']['rotor_speed_rad_s'])<.04)
            peak=max((max(a['force_norm_N']) for a in data),default=float('inf'))
            physics[atom]=dict(passed=bool(p and contact(p) and min_angle<-.5 and max_angle>.5 and returned and peak<=5.),
                angle_range_deg=[min_angle,max_angle],returned=returned,peak_contact_N=peak)
    checks['sensor_information_valid']=bool(windows) and all(w['passed'] for w in windows.values())
    checks['physical_excitation_valid']=bool(physics) and all(p['passed'] for p in physics.values())
    auxiliary={};meta_path=directory/'vla/recording.json'
    if meta_path.exists():
        meta=json.loads(meta_path.read_text());steps=[];fem=[]
        for shard in meta.get('shards',[]):
            with np.load(directory/'vla'/shard['path'],allow_pickle=False) as a:
                steps.extend(a['robot_step'].tolist());fem.extend(a['native_FEM_frame'].tolist())
        gaps=[b-a for a,b in zip(steps,steps[1:]) if b-a!=4]
        auxiliary=dict(frames=len(steps),cadence_gaps=gaps,passed=bool(steps and not gaps and np.array_equal(np.diff(steps),np.diff(fem))))
        checks['independent_30Hz_record_valid']=auxiliary['passed']
    else:checks['independent_30Hz_record_valid']=False
    return dict(protocol='probe7-native-v2-native-QC',task=r['task'],passed=all(checks.values()),checks=checks,
        windows=windows,physics=physics,auxiliary=auxiliary,error=r.get('error'),
        physical_steps_added=0,formal_collection_admitted=False,one_engineering_case_only=True)
