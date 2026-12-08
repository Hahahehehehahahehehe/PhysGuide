import crypto from 'node:crypto';
import {taskContract,validateNativeGoal} from './tasks.mjs';
import {IMAGE_NAMES,validatePolicySpec} from './prompt.mjs';
import {validateCalibration,calibrationFromObservation,cameraObservations,actuatorObservations,actuatorReadback} from './calibration.mjs';
import {publicExecutionError} from './errors.mjs';
const finite=x=>typeof x==='number'&&Number.isFinite(x);
const vector=(v,n)=>Array.isArray(v)&&v.length===n&&v.every(finite);
const pickNumbers=(o,keys)=>Object.fromEntries(keys.filter(k=>finite(o?.[k])).map(k=>[k,o[k]]));
const pickBools=(o,keys)=>Object.fromEntries(keys.filter(k=>typeof o?.[k]==='boolean').map(k=>[k,o[k]]));
export function publicMotionReadback(robot,limits){
 const m=robot?.tcp_motion_readback;
 const unknown={valid:false,source:'robot_pose_history',reason:'insufficient_consecutive_robot_pose_samples'};
 if(m?.valid!==true)return unknown;
 if(m.source!=='Own consecutive native TCP poses; second-order backward endpoint estimate'||
    m.native_samples!==3||!finite(robot.time_s)||!Number.isInteger(robot.control_step)||
    !finite(m.sample_time_s)||Math.abs(m.sample_time_s-robot.time_s)>1e-8||
    !vector(m.linear_velocity_m_s,3)||!vector(m.angular_velocity_rad_s,3))throw Error('Unbound robot motion readback');
 const linear_speed_m_s=Math.hypot(...m.linear_velocity_m_s),angular_speed_rad_s=Math.hypot(...m.angular_velocity_rad_s);
 const result={valid:true,source:'robot_pose_history',frame:'world',sample_control_step:robot.control_step,
  sample_time_s:robot.time_s,native_samples:3,linear_velocity_m_s:[...m.linear_velocity_m_s],
  angular_velocity_rad_s:[...m.angular_velocity_rad_s],linear_speed_m_s,angular_speed_rad_s};
 if(finite(limits.linear_velocity_tolerance_m_s)&&finite(limits.angular_velocity_tolerance_rad_s)){
  result.within_stop_tolerances=linear_speed_m_s<=limits.linear_velocity_tolerance_m_s&&angular_speed_rad_s<=limits.angular_velocity_tolerance_rad_s;
  result.stop_tolerances={linear_m_s:limits.linear_velocity_tolerance_m_s,angular_rad_s:limits.angular_velocity_tolerance_rad_s};
 }
 return result;
}
export function proprio10(robot){
 if(!vector(robot?.tcp_wxyz,7)||!finite(robot?.gripper_width_m))throw Error('Missing proprioception');
 const [x,y,z,w,qx,qy,qz]=robot.tcp_wxyz;
 if(Math.abs(w*w+qx*qx+qy*qy+qz*qz-1)>1e-4)throw Error('Invalid proprioception quaternion');
 return [x,y,z,1-2*(qy*qy+qz*qz),2*(qx*qy+w*qz),2*(qx*qz-w*qy),
  2*(qx*qy-w*qz),1-2*(qx*qx+qz*qz),2*(qy*qz+w*qx),robot.gripper_width_m];
}
function initialJawGeometry(raw,robot){
 // A fixed startup sample avoids turning the native unloaded gate into live contact feedback.
 const g=raw.gripper_geometry_readback;
 if(raw.observation_version!==0||g?.available!==true||g.source!=='own unloaded native gel surfaces'||
    g.object_state_used!==false||g.physics_advanced!==false||g.correction_applied!==false||
    g.valid_only_at_observed_pose_and_aperture!==true||g.sample_age_s!==0||
    g.control_step!==raw.robot.control_step||g.gripper_width_m!==robot.gripper_width_m)return null;
 const {sensing_gap_m,midplane_offset_TCP_local_Y_m,target_TCP_correction_world_m}=g;
 if(!finite(sensing_gap_m)||sensing_gap_m<=0||!finite(midplane_offset_TCP_local_Y_m)||
    !vector(target_TCP_correction_world_m,3))return null;
 const correction=robot.proprio10.slice(6,9).map(axis=>-midplane_offset_TCP_local_Y_m*axis);
 if(correction.some((v,i)=>Math.abs(v-target_TCP_correction_world_m[i])>1e-8))return null;
 return {sensing_gap_m,midplane_offset_TCP_local_Y_m,target_TCP_correction_world_m:[...target_TCP_correction_world_m]};
}
export function privilegedContactForce(raw,spec){
 if(spec.task!=='inertia')return undefined;
 const base={privileged:true,source:'native_FEM_contact_force_projection',frame:'current_TCP_closing_axis',units:'N'};
 const r=raw.gripper_force_readback;
 if(!r||!vector(r.per_jaw_n,2)||r.per_jaw_n.some(x=>x<0)||!finite(r.sample_time_s)||!finite(raw.robot?.time_s)||r.sample_time_s>raw.robot.time_s+1e-8)
  return {...base,valid:false,reason:'contact_force_sample_unavailable'};
 return {...base,valid:true,closing_axis_force_N:{left_tactile:r.per_jaw_n[0],right_tactile:r.per_jaw_n[1]},
  sample_time_s:r.sample_time_s,age_s:Math.max(0,raw.robot.time_s-r.sample_time_s)};
}
export function publicObservation(raw,spec,budget,calibration){
 validatePolicySpec(spec);const task=taskContract(spec.task);
 validateCalibration(calibration);
 if(calibrationFromObservation(raw,spec).calibration_id!==calibration.calibration_id)throw Error('Equipment calibration changed');
 validateNativeGoal(spec.task,raw?.episode?.goal);
 if(!Number.isInteger(raw.observation_version)||raw.observation_version<0||typeof raw.observation_token!=='string'||!/^[a-f0-9]{32}$/.test(raw.observation_token))throw Error('Invalid native observation binding');
 if(spec.task==='youngs'&&raw.sensors?.policy_visual_boundary?.profile!=='no_simulator_diagnostics_v1')throw Error('Oracle diagnostic display has not been excluded from policy images');
 const nativeEvidence=raw.episode.property_evidence;
 const props={};
 if(nativeEvidence){
  const expected=spec.property_mode==='ground_truth'?'ground_truth':null;
  if(expected&&nativeEvidence.source!==expected)throw Error('Property mode mismatch');
  if(spec.property_mode==='learned'&&(nativeEvidence.source==='ground_truth'||nativeEvidence.ground_truth_supplied))throw Error('Oracle property in learned condition');
  for(const k of task.properties){if(!finite(nativeEvidence.properties?.[k]))throw Error('Missing declared property');props[k]=nativeEvidence.properties[k];}
 }
 if(spec.property_mode==='ground_truth'&&!nativeEvidence)throw Error('Missing GT evidence');
 if(spec.property_mode==='learned'){
  if(nativeEvidence&&(nativeEvidence.source!=='learned_predictor'||nativeEvidence.ground_truth_supplied!==false||nativeEvidence.checkpoint_sha256!=='0d324da5b7be1d68a73db11cab53f6e4b8a57b40d944426cff20e48fb0378ac2'))throw Error('Unqualified learned property evidence');
  if(['handoff','main','complete'].includes(raw.episode.stage)&&!nativeEvidence)throw Error('Main requires qualified learned evidence');
 }
 const stage=['probe','handoff','main','complete','closed'].includes(raw.episode.stage)?raw.episode.stage:'unknown';
 const robot={tcp_wxyz:[...raw.robot.tcp_wxyz],gripper_width_m:raw.robot.gripper_width_m,proprio10:proprio10(raw.robot),
  tcp_motion_readback:publicMotionReadback(raw.robot,calibration.action_capabilities.limits)};
 const jawGeometry=initialJawGeometry(raw,robot);
 return {schema_version:3,observation_version:raw.observation_version,observation_token:raw.observation_token,
  robot,clock:pickNumbers(raw.robot,['control_step','time_s']),
  ...(jawGeometry?{gripper_geometry_readback:jawGeometry}:{}),
  episode:{task:spec.task,stage,main_elapsed_s:finite(raw.episode.main_elapsed_s)?raw.episode.main_elapsed_s:null,
   ...(spec.property_mode==='learned'?{required_probes:[...task.probes],completed_probes:task.probes.filter(a=>(raw.episode.completed_probes??[]).includes(a))}:{}),
   property_evidence:nativeEvidence?{source:spec.property_mode==='ground_truth'?'declared_GT_oracle':'frozen_predictor',properties:props}:null},
  budget:{...budget,...pickNumbers(raw,['remaining_steps','remaining_decisions','remaining_wall_time_s'])},
  ...(spec.task==='inertia'?{tactile_contact_force:privilegedContactForce(raw,spec)}:{}),
  calibration_id:calibration.calibration_id,
  cameras:cameraObservations(raw,calibration),
  actuators:actuatorObservations(raw,calibration.action_capabilities.registered_actuators),
  ...pickBools(raw,['terminated','failed'])};
}
function actionReceipts(raw,requestedActions){
 if(!Array.isArray(requestedActions)||!Array.isArray(raw.actions)||
    !Number.isInteger(raw.discarded_suffix)||raw.discarded_suffix<0||
    raw.actions.length+raw.discarded_suffix!==requestedActions.length||
    raw.actions.some((result,index)=>result?.action!==requestedActions[index]?.action)){
  throw Error('Native action receipt does not match submitted chunk');
 }
 const firstUnconfirmed=raw.actions.length;
 // A backend exception can occur after stepping the current atom but before
 // recording its result. Only the subsequent atoms are known to be skipped.
 const unconfirmed=raw.failed&&(Object.hasOwn(raw,'backend_error')||Object.hasOwn(raw,'fault_evidence'));
 return requestedActions.map(({action},action_index)=>({
  action_index,action,status:action_index<firstUnconfirmed?'executed':
   action_index===firstUnconfirmed&&unconfirmed?'unconfirmed':'skipped',
  ...(action_index>=firstUnconfirmed?{reason:action_index===raw.parameter_rejection?.action_index?'action_parameter_rejected':action_index===firstUnconfirmed&&unconfirmed?'execution_fault_before_complete_receipt':raw.terminated?'episode_ended_before_dispatch':'chunk_stopped_after_previous_action'}:{})
 }));
}
function apertureMotion(before,after,steps,limits){
 // Encoder endpoints only. Never infer contact, force readiness or object motion.
 if(!before||!after||![before.gripper_width_m,after.gripper_width_m,before.time_s,after.time_s].every(finite)||
    !Number.isInteger(before.control_step)||!Number.isInteger(after.control_step)||!Number.isInteger(steps)||steps<0||
    after.control_step-before.control_step!==steps||
    Math.abs(after.time_s-before.time_s-steps*limits.control_dt_s)>1e-7)return null;
 const closing_change_m=before.gripper_width_m-after.gripper_width_m;
 return {source:'own_aperture_encoder_endpoints',start_control_step:before.control_step,end_control_step:after.control_step,
  start_aperture_m:before.gripper_width_m,end_aperture_m:after.gripper_width_m,closing_change_m,
  direction:Math.abs(closing_change_m)<=limits.gripper_tolerance_m?'within_encoder_tolerance':closing_change_m>0?'closing':'opening',
  comparison_tolerance_m:limits.gripper_tolerance_m,contact_inferred:false};
}
export function publicReply(raw,operation,spec,budget,calibration,requestedActions,previousObservation=null){
 if(operation==='observe')return publicObservation(raw,spec,budget,calibration);
 // No spread/copy of the native result: private score/force/contact fields can nest anywhere.
 const value={...pickBools(raw,['terminated','failed']),status:raw.failed?'execution_failed':raw.terminated?'episode_ended':'receipt_received'};
 if(operation==='execute_probe'){
  if(!taskContract(spec.task).probes.includes(raw.probe_atom)||raw.probe_completed!==true||raw.physical_repeated!==false)throw Error('Invalid complete-probe receipt');
  value.probe_receipt={atom:raw.probe_atom,completed:true,already_completed:raw.already_completed===true,physical_repeated:false};
 }
 if(operation==='predict'){
  if(raw.prediction_completed!==true||raw.model_inference_repeated!==false)throw Error('Invalid prediction receipt');
  value.prediction_receipt={completed:true,already_completed:raw.already_completed===true,model_inference_repeated:false};
 }
 const error=publicExecutionError(raw);if(error)value.execution_error=error;
 if(raw.parameter_rejection){
  const r=raw.parameter_rejection;
  if(!['force_reference_rate_exceeded','force_target_out_of_range','force_ramp_duration_invalid','motion_path_not_monotone'].includes(r.code)||
    r.execution_status!=='not_started'||r.motor_commands_submitted!==false||r.action_index!==raw.actions.length)throw Error('Unregistered parameter rejection');
  value.parameter_rejection={code:r.code,action_index:r.action_index,execution_status:'not_started',motor_commands_submitted:false,
   message:r.code==='motion_path_not_monotone'?'当前带速起点与请求位移、时长、末速组合无法生成单调轨迹；整个动作块未执行。':r.code==='force_reference_rate_exceeded'?'夹力参考变化率超过每爪 200 N/s；本动作及后续动作未执行。':'夹力参数不符合公布范围；本动作及后续动作未执行。',
   ...(r.code==='motion_path_not_monotone'?{scope:'whole_chunk_preflight',physics_steps_added:0}:{}),
   guidance:r.code==='motion_path_not_monotone'?'已有运动参考保持；没有隐式停车、开爪或制动。依据当前本体运动及原接口限制修正未执行块的位移、时长或末速；如需停车，显式请求有界制动。不重放已执行历史。':'已执行的前缀不重放。依据新观测回执和工具说明修正未执行的动作；不返回内部夹力参考或实测力。'};
 }
 if(operation==='execute')value.action_receipts=actionReceipts(raw,requestedActions);
 if(raw.next_observation)value.next_observation=publicObservation(raw.next_observation,spec,budget,calibration);
 // Native target_reached combines pose AND solver-derived force readiness.
 // Even that boolean would leak privileged force feedback, so do not forward it.
 if(Array.isArray(raw.actions))value.robot_feedback=raw.actions.map((o,index)=>({
  ...pickNumbers(o,['steps_executed','duration_executed_s','position_error_m','rotation_error_rad','gripper_error_m','gripper_settle_steps']),
  ...(o.actual&&o.tcp_motion_readback?{tcp_motion_readback:publicMotionReadback({...o.actual,tcp_motion_readback:o.tcp_motion_readback},calibration.action_capabilities.limits)}:{}),
  ...(requestedActions?.[index]?.action==='TRACK_TCP'&&!Object.hasOwn(requestedActions[index],'target_linear_velocity_m_s')&&!Object.hasOwn(requestedActions[index],'target_angular_velocity_rad_s')&&finite(o.position_error_m)&&finite(o.rotation_error_rad)?{
   pose_goal_reached:o.position_error_m<=calibration.action_capabilities.limits.position_tolerance_m&&o.rotation_error_rad<=calibration.action_capabilities.limits.rotation_tolerance_rad
  }:{}),
  ...(requestedActions?.[index]?.action==='SET_GRIPPER'&&finite(requestedActions[index].gripper_width_m)?{
   aperture_target_m:requestedActions[index].gripper_width_m,
   ...(finite(requestedActions[index].duration_s)?{requested_duration_s:requestedActions[index].duration_s}:{}),
   ...(finite(o.duration_executed_s)&&finite(requestedActions[index].duration_s)?{duration_extended:o.duration_executed_s>requestedActions[index].duration_s+1e-9}:{}),
   ...(finite(o.gripper_error_m)?{aperture_goal_reached:o.gripper_error_m<=calibration.action_capabilities.limits.gripper_tolerance_m}:{}),
   ...(finite(o.gripper_error_m)&&o.gripper_error_m>calibration.action_capabilities.limits.gripper_tolerance_m?{
    completion_error:{code:'aperture_target_not_reached',message:'该开度动作已执行，但窗口结束时编码器开度仍未进入原到位容差；不代表夹住物体。',
     details:{absolute_error_m:o.gripper_error_m,tolerance_m:calibration.action_capabilities.limits.gripper_tolerance_m}}
   }:{}),
  }:{}),
  ...(requestedActions?.[index]?.action==='SET_GRIPPER'?(()=>{
   const before=index===0?(previousObservation?{...previousObservation.robot,...previousObservation.clock}:null):raw.actions[index-1]?.actual;
   const motion=apertureMotion(before,o.actual,o.steps_executed,calibration.action_capabilities.limits);
   return motion?{aperture_motion:motion}:{};
  })():{}),
  ...(['stationary_reference','continuous_pose_reference','explicit_moving_reference'].includes(o.arm_reference_policy)?{arm_reference_policy:o.arm_reference_policy}:{}),
  ...(o.actuator_status?{actuator_status:actuatorReadback(o.actuator_status,calibration.action_capabilities.registered_actuators,raw.next_observation?.robot?.control_step??null)}:{})
 }));
 for(const feedback of value.robot_feedback??[]){
  const motion=feedback.tcp_motion_readback;
  if(feedback.arm_reference_policy==='stationary_reference'&&motion?.within_stop_tolerances===false){
   feedback.motion_warning={code:'robot_still_moving',message:'已提交静止手臂参考，但本时刻机器人实测仍在运动；动作窗口完成不等于已停稳。'};
  }
 }
 return value;
}
export function publicImages(value,raw,operation){
 const obs=operation==='observe'?raw:raw.next_observation;
 if(!obs){if((value??[]).length)throw Error('Unbound images');return [];}
 if(!Number.isInteger(obs.sensors?.control_step)||obs.sensors.control_step!==obs.robot?.control_step)throw Error('Image/proprioception clock mismatch');
 if(!Array.isArray(value)||value.length!==IMAGE_NAMES.length)throw Error('Missing sensor channels');
 const metadata=obs.sensors?.images;
 return IMAGE_NAMES.map(name=>{
  const matches=value.filter(i=>i.name===name),bound=(metadata??[]).filter(i=>i.name===name);
  if(matches.length!==1||bound.length!==1)throw Error('Unexpected image channel');
  const i=matches[0];
  if(i.mimeType!=='image/png'||typeof i.data!=='string'||i.data.length>12*1024*1024)throw Error('Invalid image encoding');
  const bytes=Buffer.from(i.data,'base64');
  if(bytes.length<8||bytes.subarray(0,8).toString('hex')!=='89504e470d0a1a0a'||crypto.createHash('sha256').update(bytes).digest('hex')!==i.sha256||i.sha256!==bound[0].sha256)throw Error('Image hash/binding mismatch');
  if(bytes.length<24||bytes.subarray(12,16).toString()!=='IHDR')throw Error('Missing PNG dimensions');
  if(name.startsWith('camera_')){
   const expected=bound[0].calibration?.image_size_wh;
   if(!expected||bytes.readUInt32BE(16)!==expected[0]||bytes.readUInt32BE(20)!==expected[1])throw Error('Camera calibration/image resolution mismatch');
  }
  return {name,type:'image',mimeType:i.mimeType,data:i.data};
 });
}
// Deliberately do not put the raw exception in a model-visible message.
export function publicError(kind='command_rejected'){
 const allowed=['command_rejected','invalid_arguments','stale_observation','decision_budget_exhausted','transport_unresolved','boundary_validation_failed','episode_ended'];
 return {isError:true,content:[{type:'text',text:JSON.stringify({error:allowed.includes(kind)?kind:'command_rejected',
  guidance:kind==='transport_unresolved'?'Execution is unresolved. Do not submit a replacement.':'Use the public interface and the latest receipt; no hidden-state diagnostic is available.'})}]};
}
