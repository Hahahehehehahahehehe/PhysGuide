import crypto from 'node:crypto';
import {taskContract} from './tasks.mjs';
export const EQUIPMENT_PROFILE='equipment_calibration_v1';
export const ROBOT_PARTS=[...Array.from({length:8},(_,i)=>`panda_link${i}`),'panda_hand','panda_leftfinger','panda_rightfinger','gelsight_mini_case_left','gelsight_mini_case_right','gelpad_left','gelpad_right'];
const JOINT_NAMES=[...Array.from({length:8},(_,i)=>`panda_joint${i+1}`),'panda_hand_joint','panda_finger_joint1','panda_finger_joint2','gsmini_left_joint','gsmini_right_joint'];
const BODY_NAMES=[...ROBOT_PARTS,'panda_link8'];
const LIMITS=['max_atom_s','max_chunk_s','control_dt_s','max_translation_m','max_rotation_rad','max_translation_speed_m_s','max_rotation_speed_rad_s','max_translation_acceleration_m_s2','max_rotation_acceleration_rad_s2','max_gripper_width_m','max_gripper_speed_m_s','max_gripper_acceleration_m_s2','max_gripper_force_per_jaw_n','position_tolerance_m','rotation_tolerance_rad','gripper_tolerance_m','linear_velocity_tolerance_m_s','angular_velocity_tolerance_rad_s','max_tracking_position_error_m','max_tracking_rotation_error_rad','default_hold_s','default_force_settle_s'];
const finite=x=>typeof x==='number'&&Number.isFinite(x);
function check(ok,message){if(!ok)throw Error(message);}
function vector(v,n){check(Array.isArray(v)&&v.length===n&&v.every(finite),'Invalid calibration vector');return [...v];}
function integer(x){check(Number.isInteger(x)&&x>=0,'Invalid calibration clock');return x;}
function sha(s){check(typeof s==='string'&&/^[a-f0-9]{64}$/.test(s),'Invalid calibration SHA');return s;}
export const canonical=x=>JSON.stringify(x,(_,v)=>v&&typeof v==='object'&&!Array.isArray(v)?Object.fromEntries(Object.keys(v).sort().map(k=>[k,v[k]])):v);
export const digest=x=>crypto.createHash('sha256').update(canonical(x)).digest('hex');
export function matrix(t,n=4){
 check(Array.isArray(t)&&t.length===n,'Invalid calibration matrix');const r=t.map(row=>vector(row,n));
 if(n===4){
  check(r[3].every((x,i)=>Math.abs(x-(i===3?1:0))<1e-8),'Invalid transform bottom row');
  for(let i=0;i<3;i++)for(let j=0;j<3;j++)check(Math.abs(r.reduce((s,row,k)=>k<3?s+row[i]*row[j]:s,0)-(i===j?1:0))<2e-4,'Non-rigid calibration transform');
  const det=r[0][0]*(r[1][1]*r[2][2]-r[1][2]*r[2][1])-r[0][1]*(r[1][0]*r[2][2]-r[1][2]*r[2][0])+r[0][2]*(r[1][0]*r[2][1]-r[1][1]*r[2][0]);
  check(Math.abs(det-1)<2e-4,'Mirrored camera transform');
 }
 return r;
}
export const multiply=(a,b)=>a.map(row=>b[0].map((_,j)=>row.reduce((s,x,k)=>s+x*b[k][j],0)));
const close=(a,b,eps=1e-6)=>a.every((row,i)=>row.every((x,j)=>Math.abs(x-b[i][j])<=eps));
function intrinsics(k){const m=matrix(k,3);check(m[0][0]>0&&m[1][1]>0&&close([m[2]],[[0,0,1]]),'Invalid camera intrinsics');return m;}
function size(v){const s=vector(v,2);check(s.every(x=>Number.isInteger(x)&&x>0&&x<=16384),'Invalid camera resolution');return s;}
function uniqueBy(rows,names){check(Array.isArray(rows)&&rows.length===names.length,'Incomplete registered equipment');return names.map(name=>{const r=rows.filter(x=>x.name===name);check(r.length===1,'Missing/duplicate equipment');return r[0];});}
const SEMANTICS={
 units:'metres, radians, simulation seconds; homogeneous column vectors; wxyz quaternion',
 table:'Horizontal calibrated work surface: world Z = table_height_world_m; plane normal [0,0,1]. No object/support/goal coordinates.',
 robot:'Franka Panda with paired GSmini. Joint frames/limits and part-local mesh AABBs are unloaded CAD calibration, not live object geometry or a collision-free workspace.',
 joints:'T_parent_from_joint and T_child_from_joint are CAD joint frames; revolute limits in radians, prismatic limits in metres; fixed joints have no axis/limits.',
 gripper:'width is the sum of native finger joint displacements, not the loaded gel-face gap. Local TCP Y is jaw closing axis. Bounds include the full unloaded pad volume; they are not a contact patch or force estimate.',
 camera:'CV axes +X right, +Y down, +Z forward; image pixel centres u right/v down. Pinhole, zero distortion. K_image applies to delivered pixels; resize affine uses the half-pixel convention. RGB calibration gives rays, not measured depth.',
 extrinsics:'Head camera is base-mounted; wrist camera is hand-mounted. Mount transforms are static. T_world_from_camera_cv and its inverse accompany each delivered frame.',
 actuator:'Commanded state is an output request. Effective state is the last completed device interval, not measured torque or object stability. null means no confirmed readback; age is explicit.',
 source:'Robot asset CAD + registered tabletop survey + camera calibration + robot encoder/FK poses. No object state, contact solver force, private score or strategy.'
};
function normalize(e,cap){
 check(e?.profile===EQUIPMENT_PROFILE,'Missing equipment calibration');
 check(finite(e.table_height_world_m)&&Math.abs(e.table_height_world_m)<10,'Invalid table calibration');
 const bounds=uniqueBy(e.link_local_bounds,ROBOT_PARTS).map(b=>{
  const lo=vector(b.minimum_m,3),hi=vector(b.maximum_m,3),sz=hi.map((x,i)=>x-lo[i]);check(sz.every(x=>x>0&&x<2),'Invalid robot CAD dimensions');
  return {name:b.name,minimum_m:lo,maximum_m:hi,size_m:sz};
 });
 const joints=uniqueBy(e.joints,JOINT_NAMES).map(j=>{
  check(BODY_NAMES.includes(j.parent)&&BODY_NAMES.includes(j.child)&&['fixed','revolute','prismatic'].includes(j.type),'Unregistered robot joint');
  const r={name:j.name,parent:j.parent,child:j.child,type:j.type,T_parent_from_joint:matrix(j.T_parent_from_joint),T_child_from_joint:matrix(j.T_child_from_joint)};
  if(j.type!=='fixed'){check(['X','Y','Z'].includes(j.axis),'Invalid joint axis');r.axis=j.axis;r.limits=vector(j.limits,2);check(r.limits[0]<r.limits[1],'Invalid joint limits');}
  return r;
 });
 const cameras=uniqueBy(e.cameras,['camera_head','camera_wrist']).map(c=>{
  check(c.parent_frame===(c.name==='camera_head'?'panda_link0':'panda_hand'),'Invalid camera mount');
  const native=size(c.native_image_size_wh),image=size(c.image_size_wh),sx=image[0]/native[0],sy=image[1]/native[1];
  const affine=matrix(c.native_to_image_pixel_affine,3),kn=intrinsics(c.K_native),ki=intrinsics(c.K_image);
  check(close(affine,[[sx,0,(sx-1)/2],[0,sy,(sy-1)/2],[0,0,1]])&&close(multiply(affine,kn),ki),'Camera resize/intrinsic mismatch');
  return {name:c.name,parent_frame:c.parent_frame,T_parent_from_camera_cv:matrix(c.T_parent_from_camera_cv),native_image_size_wh:native,image_size_wh:image,K_native:kn,K_image:ki,native_to_image_pixel_affine:affine};
 });
 check(Array.isArray(e.geometry_layer_sha256)&&e.geometry_layer_sha256.length>0&&e.geometry_layer_sha256.length<50,'Missing CAD source pins');
 const equipment={profile:EQUIPMENT_PROFILE,table_height_world_m:e.table_height_world_m,T_world_from_base:matrix(e.T_world_from_base),T_hand_from_tcp:matrix(e.T_hand_from_tcp),
  asset_sha256:sha(e.asset_sha256),geometry_layer_sha256:e.geometry_layer_sha256.map(sha).sort(),link_local_bounds:bounds,joints,cameras};
 const limits=Object.fromEntries(LIMITS.filter(k=>finite(cap?.limits?.[k])).map(k=>[k,cap.limits[k]]));
 for(const k of ['workspace_min_m','workspace_max_m'])if(cap?.limits?.[k]!==undefined)limits[k]=vector(cap.limits[k],3);
 check(limits.control_dt_s>0&&limits.max_gripper_width_m>0,'Missing robot action calibration');
 check(Array.isArray(cap?.registered_actuators)&&cap.registered_actuators.every(x=>x==='support_latch')&&cap.registered_actuators.length<=1,'Unregistered physical device');
 const action_capabilities={limits,force_command_supported:cap.force_command_supported===true,linear_force_ramp_supported:cap.linear_force_ramp_supported===true,registered_actuators:[...cap.registered_actuators]};
 if(cap.executor_interface!==undefined){
  const x=cap.executor_interface;
  const expected={profile:'common_v3_interface_limits_v1',force:{positive_range_per_jaw_n:[.5,80],zero_target_supported:true,default_ramp_s:.4,max_reference_rate_per_jaw_n_s:200,initial_seek_per_finger_m_s:.001,unilateral_seek_per_finger_m_s:.0005},arm:{joint_speed_caps_rad_s:[2.175,2.175,2.175,2.175,2.61,2.61,2.61],joint_acceleration_cap_rad_s2:8,joint_limit_margin_rad:.005},stop:{arm_velocity_rad_s:.01,finger_velocity_m_s:.001,consecutive_samples:3}};
  check(canonical(x)===canonical(expected),'Unregistered executor interface profile');
  action_capabilities.executor_interface=structuredClone(expected);
 }
 if(cap.zero_force_target_supported===true&&action_capabilities.force_command_supported&&action_capabilities.linear_force_ramp_supported&&
    limits.max_gripper_force_per_jaw_n>=0.5)action_capabilities.zero_force_target_supported=true;
 if(cap.aperture_planning!==undefined){
  const a=cap.aperture_planning;
  check(a?.profile==='independent_aperture_safe_duration_v1'&&a.closing_speed_m_s===.04&&a.opening_speed_m_s===.4&&
   a.explicit_duration==='minimum_safe_window'&&a.coupled_TCP_duration==='unchanged'&&a.stationary_arm_reference_only===true&&a.preceding_aperture_only===true&&a.reference_curve==='native_quintic'&&limits.max_gripper_speed_m_s===.4,'Unregistered aperture planning profile');
  action_capabilities.aperture_planning={profile:a.profile,closing_speed_m_s:a.closing_speed_m_s,opening_speed_m_s:a.opening_speed_m_s,
   explicit_duration:a.explicit_duration,coupled_TCP_duration:a.coupled_TCP_duration,stationary_arm_reference_only:true,preceding_aperture_only:true,reference_curve:'native_quintic'};
 }
 const body={schema:EQUIPMENT_PROFILE,equipment,action_capabilities,semantics:SEMANTICS};
 return {calibration_id:digest(body),...body};
}
export function calibrationFromObservation(raw,spec){
 return normalize(raw.sensors?.equipment_calibration,{limits:raw.contract?.limits,
  force_command_supported:raw.capabilities?.bilateral_tactile_force_control,
  linear_force_ramp_supported:raw.capabilities?.linear_physical_force_ramp,
  zero_force_target_supported:raw.episode?.goal?.robot_protocol==='franka_gsmini_dynamic_v3_c03',
  ...(raw.capabilities?.aperture_planning?{aperture_planning:raw.capabilities.aperture_planning}:{}),
  ...(raw.capabilities?.executor_interface?{executor_interface:raw.capabilities.executor_interface}:{}),
  registered_actuators:taskContract(spec.task).contract.registered_actuators??[]});
}
export function validateCalibration(c){
 const normalized=normalize(c?.equipment,c?.action_capabilities);
 check(canonical(normalized)===canonical(c),'Static calibration file changed');return normalized;
}
export function cameraObservations(raw,calibration){
 const sensors=raw.sensors;check(sensors?.control_step===raw.robot?.control_step,'Camera/proprioception clock mismatch');
 integer(sensors.control_step);integer(sensors.native_step);
 return calibration.equipment.cameras.map(c=>{
  const records=sensors.images?.filter(i=>i.name===c.name);check(records?.length===1,'Missing calibrated frame');
  const i=records[0],v=i.calibration;
  check(v?.schema==='image-bound-pinhole-v1'&&v.camera===c.name&&v.image_sha256===i.sha256&&v.control_step===sensors.control_step&&v.native_step===sensors.native_step,'Stale/unbound camera calibration');
  check(v.projection_model==='pinhole'&&Array.isArray(v.distortion_coefficients)&&v.distortion_coefficients.length===0,'Unregistered optics');
  for(const k of ['K_native','K_image','native_image_size_wh','image_size_wh','native_to_image_pixel_affine'])check(canonical(v[k])===canonical(c[k]),'Static camera calibration drift');
  const world=matrix(v.T_world_from_camera_cv),inverse=matrix(v.T_camera_cv_from_world);
  check(close(multiply(world,inverse),[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],2e-4),'Camera transform inverse mismatch');
  if(c.name==='camera_head')check(close(world,multiply(calibration.equipment.T_world_from_base,c.T_parent_from_camera_cv),3e-5),'Fixed camera mount drift');
  return {name:c.name,image_sha256:sha(i.sha256),control_step:v.control_step,native_step:v.native_step,T_world_from_camera_cv:world,T_camera_cv_from_world:inverse};
 });
}
export function actuatorReadback(value,registered,currentStep=null){
 check(value&&registered.includes(value.device_id)&&typeof value.commanded_enabled==='boolean','Unregistered/invalid actuator readback');
 const output={device_id:value.device_id,commanded_enabled:value.commanded_enabled,effective:null,readback_valid:false,age_control_steps:null};
 if(value.effective!==null){
  const e=value.effective;check(e&&typeof e.enabled==='boolean','Invalid effective device state');
  const issued=integer(e.issued_control_step),effective=integer(e.effective_control_step);
  check(issued<=effective&&(currentStep===null||effective<=currentStep),'Invalid actuator readback clock');
  output.effective={enabled:e.enabled,issued_control_step:issued,effective_control_step:effective};
  output.readback_valid=true;output.age_control_steps=currentStep===null?null:currentStep-effective;
 }
 return output;
}
export function actuatorObservations(raw,registered){
 const rows=raw.capabilities?.physical_devices??[];
 check(Array.isArray(rows)&&rows.length===registered.length,'Incomplete physical-device catalog');
 return registered.map(name=>{const a=rows.filter(x=>x.device_id===name);check(a.length===1,'Missing/duplicate actuator');return actuatorReadback(a[0],registered,integer(raw.robot.control_step));});
}
