// Only robot/interface diagnostics enter the policy channel. Never echo a
// native exception: it may contain object truth, contact forces or a traceback.
import {ROBOT_PARTS} from './calibration.mjs';
import {taskContract} from './tasks.mjs';
const finite=x=>typeof x==='number'&&Number.isFinite(x);
const number='[-+]?(?:\\d+(?:\\.\\d*)?|\\.\\d+)(?:[eE][-+]?\\d+)?';
const timingPrefix='Intent timing exceeds robot capability: ';
const timingKeys={translation_speed:'max_translation_speed_m_s',rotation_speed:'max_rotation_speed_rad_s',
 translation_acceleration:'max_translation_acceleration_m_s2',rotation_acceleration:'max_rotation_acceleration_rad_s2',
 gripper_speed:'max_gripper_speed_m_s',gripper_acceleration:'max_gripper_acceleration_m_s2'};
const interfacePreflight=new Set([
 'Force ramp must match the native clock','v3 force target must be zero or at least0.5N per jaw',
 'Choose aperture or actual force intent, not both','SET_GRIPPER requires aperture or per-jaw force',
 'Force ramp requires a force target and explicit motion window','Passive HOLD cannot replace a gripper reference',
 'Passive HOLD cannot replace a force reference','STOP must end its chunk',
 'Choose one absolute world TCP goal or relative pose change','Absolute TCP goal requires a unit quaternion',
 'TRACK_TCP requires a pose goal or change','Pose change exceeds public robot capability',
 'Absolute pose change exceeds public robot capability','Unknown reference frame',
 'Terminal TCP speed exceeds public capability','Physical TCP velocity target needs an explicit time window',
 'pivot_m requires delta_rotation_rad','Gripper progress requires a width target',
 'Changing width at progress 1 requires a following SET_GRIPPER action','Gripper change at progress 1 has no physical execution time',
 'Pivot derives tangential velocity from its orbit; use end_angular_velocity_rad_s for a smooth timed arc',
 'Smooth pivot needs duration, nonzero rotation and zero additional translation',
 'SET_ACTUATOR requires a registered device identifier','SET_ACTUATOR enabled must be boolean',
 'Device actuation preserves existing robot/gripper commands',
 'Public task force constraint exceeded; robot hardware capability is unchanged'
]);
function timingDetails(text,calibration){
 if(!text.startsWith(timingPrefix))return null;
 const body=text.slice(timingPrefix.length);
 const entry=new RegExp(`'(${Object.keys(timingKeys).join('|')})': \\{'required': (${number}), 'limit': (${number})\\}`,'g');
 const matches=[...body.matchAll(entry)];
 if(!matches.length||body!=='{'+matches.map(x=>x[0]).join(', ')+'}')return null;
 const limits=calibration.action_capabilities.limits,aperture=calibration.action_capabilities.aperture_planning;
 const violations=[];
 for(const m of matches){
  const [required,limit]=[Number(m[2]),Number(m[3])];if(!finite(required)||!finite(limit)||required<0||limit<=0)return null;
  const registered=[limits[timingKeys[m[1]]]];
  if(m[1]==='gripper_speed'&&aperture)registered.push(aperture.closing_speed_m_s,aperture.opening_speed_m_s);
  // An older native adapter did not advertise its smaller closing cap. Explain
  // the channel without publishing an unregistered numeric capability.
  violations.push({channel:m[1],...(registered.some(x=>finite(x)&&Math.abs(x-limit)<1e-9)?{required,limit}:{})});
 }
 return {violations};
}
export function publicRejection(error,{operation,actions=[],calibration,spec}){
 const text=typeof error==='string'?error:'';
 let code='unclassified_native_rejection',message='原生端拒绝请求；该异常尚未登记为可公开的机器人诊断。',details={},preflight=false;
 const timing=timingDetails(text,calibration);
 const numeric=/^(gripper_width_m|gripper_force_per_jaw_n|duration_s|gripper_force_ramp_s) outside its finite range$/.exec(text);
 const plane=new RegExp(`^Planned rigid tool penetrates registered fixed support plane; body=([a-zA-Z0-9_]+), native_interval=(\\d+), signed_clearance_m=(${number}), plane_height_m=(${number})\\. No motor command submitted\\. Use own_rigid_tool_geometry to choose a clear pose; no automatic correction is applied\\.$`).exec(text);
 if(interfacePreflight.has(text)){
  code='action_interface_constraint';message=text;preflight=true;
 }else if(text==='Stale or missing observation receipt'||text==='Physics advanced after observation'){
  code='stale_observation_receipt';message='观测回执已过期或与当前控制步不一致；本次动作块未执行，请重新 observe 后决策。';preflight=true;
 }else if(text==='Action ID reused for another request'||text==='Action ID reused with different request'){
  code='action_id_conflict';message='同一 action_id 被用于不同请求；本次请求未执行。已执行的旧请求不会被覆盖或重放。';preflight=true;
 }else if(timing){code='motion_limit_exceeded';message='请求的运动时长不足，参考轨迹超过机器人速度或加速度限制。';details=timing;preflight=true;}
 else if(plane&&ROBOT_PARTS.includes(plane[1])&&Number.isSafeInteger(Number(plane[2]))&&
   finite(Number(plane[3]))&&Math.abs(Number(plane[3]))<10&&
   Math.abs(Number(plane[4])-calibration.equipment.table_height_world_m)<1e-6){
  code='robot_support_plane_collision';message='请求轨迹中的机器人自身碰撞体将穿过已标定支撑平面；未下发电机命令。';
  details={robot_body:plane[1],native_interval:Number(plane[2]),signed_clearance_m:Number(plane[3]),plane_height_world_m:calibration.equipment.table_height_world_m};preflight=true;
 }else if(numeric){
  code='action_parameter_out_of_range';message='动作参数超出公开接口允许的有限数值范围。';details={field:numeric[1]};preflight=true;
  const limits=calibration.action_capabilities.limits;
  const field=numeric[1],maximum=field==='gripper_width_m'?limits.max_gripper_width_m:field==='gripper_force_per_jaw_n'?limits.max_gripper_force_per_jaw_n:field==='duration_s'?limits.max_atom_s:null;
  if(finite(maximum))details.maximum=maximum;
  if(field==='gripper_width_m')details.minimum=0;
 }else if(text==='Complete the public physical force handoff before main'){
  code='main_force_command_handoff_required';message='主阶段要求先用 SET_GRIPPER 提交力控目标，并满足任务契约中的目标上限。此错误不是实测夹力或已夹住物体的证明。';
  details={required_command_mode:'force',...(spec&&finite(taskContract(spec.task).contract.main_force_limit_per_jaw_n)?{max_commanded_target_per_jaw_n:taskContract(spec.task).contract.main_force_limit_per_jaw_n}:{})};preflight=true;
 }else if(text==='Declare an allowed physical transport force with SET_GRIPPER before main'){
  code='main_transport_force_command_invalid';message='进入主阶段前的夹力指令不符合当前任务契约中的合法档位。';
  details=spec&&Array.isArray(taskContract(spec.task).contract.legal_transport_force_per_jaw_n)?{allowed_commanded_targets_per_jaw_n:[...taskContract(spec.task).contract.legal_transport_force_per_jaw_n]}:{};preflight=true;
 }else if(text==='Main transport must retain its declared physical force recipe'){
  code='main_transport_force_change_forbidden';message='当前主阶段禁止更改已声明的夹力目标；本次动作块未执行。';preflight=true;
 }else if(text==='Force ramp needs an established force reference and declared ramp capability'){
  code='force_ramp_reference_required';message='力斜坡要求已有力控指令参考，且设备已声明支持力斜坡。';preflight=true;
 }else if(text==='Planned chunk exceeds simulation-time budget'){
  code='planned_chunk_duration_exceeded';message='规划后的动作块累计时长超过公布的单块上限；请拆分动作块。';details={max_chunk_s:calibration.action_capabilities.limits.max_chunk_s};preflight=true;
 }else if(text==='No feasible default duration within max_atom_s'){
  code='no_feasible_action_duration';message='在公布的单动作时长上限内无法规划满足原动作限制的时间窗。';details={max_atom_s:calibration.action_capabilities.limits.max_atom_s};preflight=true;
 }else if(text==='Planned path enclosure outside robot workspace'){
  code='robot_workspace_violation';message='请求的机器人自身运动轨迹超出登记工作空间。';preflight=true;
 }else if(text==='Unregistered physical device'){
  code='unregistered_actuator';message='请求的设备未在当前场景的公开设备表中登记。';preflight=true;
 }else if(text.startsWith('duration_s must match the declared control clock; nearest duration is ')){
  const n=text.slice('duration_s must match the declared control clock; nearest duration is '.length);
  if(new RegExp(`^${number}$`).test(n)&&finite(Number(n))&&Number(n)>0){code='duration_not_on_control_clock';message='动作时长没有对齐公开控制步长。';details={control_dt_s:calibration.action_capabilities.limits.control_dt_s,nearest_duration_s:Number(n)};preflight=true;}
 }
 const payload={error:'command_rejected',code,message,details,execution_status:preflight?'not_started':'not_confirmed',
  ...(preflight?{motor_commands_submitted:false}:{}),
  guidance:preflight?'根据具体错误和已公开的机器人能力、标定与最新观测修正请求。':'原记录已保留；执行情况未确认前不要盲目重发动作。'};
 if(operation==='execute')payload.action_receipts=actions.map(({action},action_index)=>({action_index,action,status:preflight?'skipped':'unconfirmed',reason:code}));
 return {isError:true,content:[{type:'text',text:JSON.stringify(payload)}]};
}
export function publicExecutionError(raw){
 if(!raw.failed)return null;
 if(raw.termination_reason==='physical_mimic_synchronization'){
  const e=raw.fault_evidence??{},details={};
  if(finite(e.error_m)&&e.error_m>=0)details.measured_joint_difference_m=e.error_m;
  if(finite(e.limit_m)&&e.limit_m>0)details.allowed_joint_difference_m=e.limit_m;
  if(Number.isSafeInteger(e.control_step)&&e.control_step>=0)details.control_step=e.control_step;
  return {code:'gripper_synchronization_fault',message:'双指编码器同步误差触发原机器人保护；本动作可能已执行部分步骤，未确认部分不得重放。',details};
 }
 if(raw.termination_reason==='measured_tracking_guard')return {code:'robot_tracking_guard',message:'机器人自身位姿跟踪误差触发原保护，当前场景已停止。'};
 return {code:'native_execution_failed',message:'原生执行失败；未登记的私有异常不直接转发，当前未确认动作不得重放。'};
}
