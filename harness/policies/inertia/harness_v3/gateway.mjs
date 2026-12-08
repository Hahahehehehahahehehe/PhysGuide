import {DecisionBudget} from './budget.mjs';
import {publicObservation,publicReply,publicImages,publicError} from './boundary.mjs';
import {STAGE_TIMING_GUIDANCE,EXECUTOR_LIMIT_GUIDANCE,ACTION_DEPENDENCY_GUIDANCE,ACTION_RECEIPT_GUIDANCE,ACTION_WINDOW_GUIDANCE,GRIPPER_FIELD_GUIDANCE,GRIPPER_CONTACT_MODE_GUIDANCE,GRIPPER_FORCE_MODE_GUIDANCE,GRIPPER_TRANSITION_GUIDANCE,GRIPPER_UNLOAD_GUIDANCE,TCP_FIELD_GUIDANCE,PUBLIC_DECISION_GUIDANCE,GRASP_CONFIRMATION_GUIDANCE,PRE_ACTION_SCENE_GUIDANCE,TACTILE_OBSERVATION_GUIDANCE,OBSERVATION_CLOCK_GUIDANCE,MOTION_PLANNING_REJECTION_GUIDANCE,PRIVILEGED_FORCE_GUIDANCE,forceAwareGuidance,validatePolicySpec} from './prompt.mjs';
import {boundTerminal} from '../codex/atom_policy_loop.mjs';
import crypto from 'node:crypto';
import {validateCalibration} from './calibration.mjs';
import {publicRejection} from './errors.mjs';
import {taskContract} from './tasks.mjs';

function actionLimitsDescription(calibration){
 if(!calibration)return '';
 const {limits,force_command_supported,linear_force_ramp_supported}=validateCalibration(calibration).action_capabilities;
 const fields=[
  ['max_translation_m','单动作 TCP 最大平移量','m'],
  ['max_rotation_rad','单动作 TCP 最大转角','rad'],
  ['max_translation_speed_m_s','TCP 最大线速度','m/s'],
  ['max_rotation_speed_rad_s','TCP 最大角速度','rad/s'],
  ['max_translation_acceleration_m_s2','TCP 最大线加速度','m/s²'],
  ['max_rotation_acceleration_rad_s2','TCP 最大角加速度','rad/s²'],
  ['max_gripper_width_m','夹爪最大总开度','m'],
  ['max_gripper_speed_m_s','最大总开度变化速度','m/s'],
  ['max_gripper_acceleration_m_s2','最大总开度变化加速度','m/s²'],
  ['max_atom_s','单动作最长时长','s'],
  ['max_chunk_s','动作块累计最长时长','s'],
  ['control_dt_s','控制步长','s']
 ];
 fields.push(['position_tolerance_m','TCP 位置到位容差','m'],['rotation_tolerance_rad','TCP 姿态到位容差','rad'],
  ['gripper_tolerance_m','编码器总开度到位容差','m'],['linear_velocity_tolerance_m_s','显式线速度到位容差','m/s'],
  ['angular_velocity_tolerance_rad_s','显式角速度到位容差','rad/s'],['max_tracking_position_error_m','运行时位置跟踪保护上限','m'],
  ['max_tracking_rotation_error_rad','运行时姿态跟踪保护上限','rad'],['default_hold_s','HOLD 默认时长','s'],
  ['default_force_settle_s','独立夹力动作默认窗口','s']);
 if(force_command_supported)fields.push(['max_gripper_force_per_jaw_n','最大每爪夹力目标','N']);
 const values=fields.filter(([key])=>Object.hasOwn(limits,key)).map(([key,label,unit])=>`${label} ${limits[key]} ${unit}`);
 return ' 静态设备能力（本场景启动时校验，时长按仿真时间）。'+values.join('，')+'。任务或阶段契约若给出更严格的限制，须服从更严格限制；设备上限不代表当前阶段允许使用该上限，也不是控制目标。'+
  (capabilitiesAperture(calibration))+
  (limits.workspace_min_m&&limits.workspace_max_m?` 世界 TCP 规划包围盒下界 ${JSON.stringify(limits.workspace_min_m)} m、上界 ${JSON.stringify(limits.workspace_max_m)} m；它不是物体位置、完整可达域或无碰撞保证。`:'')+
  (calibration.action_capabilities.executor_interface?` 原生关节速度/加速度、关节限位余量与 STOP 判据见开场 executor_interface：${JSON.stringify(calibration.action_capabilities.executor_interface)}。这些是机器人接口能力，不是任务评分阈值。`:'')+
  `夹力模式${force_command_supported?'支持':'不可用'}，力斜坡${force_command_supported&&linear_force_ramp_supported?'支持':'不可用'}。`+
  ' 显式 duration_s 须为控制步长的整数倍。执行器按实际轨迹校验速度与加速度。除已声明可自动延时的独立开度动作外，超限的显式时长会被拒绝；省略时长时由原规划器选时。';
}
function capabilitiesAperture(calibration){
 const a=calibration.action_capabilities.aperture_planning;
 return a?` 独立 SET_GRIPPER 开度动作：总开度闭合速度上限 ${a.closing_speed_m_s} m/s，张开速度上限 ${a.opening_speed_m_s} m/s。手臂参考静止，且该开度段是动作块第一项或前面只有开度段时，使用原规划器已有的平滑开度曲线，duration_s 是最短请求窗口；规划器按原速度和加速度限值延长到安全控制步数，实际时长随回执返回。超过单动作/单块或剩余物理步预算仍拒绝。力控或机械臂动作后的开爪、带速接续及 TRACK_TCP 耦合开度不自动延长，以免改变运动或释放时序。`:'';
}

export function toolsFor(spec,actionSchema,calibration=null){
 validatePolicySpec(spec);
 const limitsDescription=actionLimitsDescription(calibration);
 const capabilities=calibration?.action_capabilities;
 const gripperGuidance=[GRIPPER_FIELD_GUIDANCE,GRIPPER_CONTACT_MODE_GUIDANCE,GRIPPER_TRANSITION_GUIDANCE,ACTION_WINDOW_GUIDANCE,GRIPPER_FORCE_MODE_GUIDANCE,EXECUTOR_LIMIT_GUIDANCE,ACTION_DEPENDENCY_GUIDANCE];
 if(actionSchema.oneOf){
  actionSchema=structuredClone(actionSchema);
  for(const atom of actionSchema.oneOf){
   const p=atom.properties;
   if(p.duration_s){p.duration_s.description=ACTION_WINDOW_GUIDANCE+' '+ACTION_DEPENDENCY_GUIDANCE;if(capabilities){p.duration_s.minimum=capabilities.limits.control_dt_s;p.duration_s.maximum=capabilities.limits.max_atom_s;delete p.duration_s.exclusiveMinimum;}}
   if(p.gripper_width_m&&capabilities)p.gripper_width_m.maximum=capabilities.limits.max_gripper_width_m;
   if(p.gripper_force_ramp_s){p.gripper_force_ramp_s.description=EXECUTOR_LIMIT_GUIDANCE;if(capabilities){p.gripper_force_ramp_s.minimum=capabilities.limits.control_dt_s;delete p.gripper_force_ramp_s.exclusiveMinimum;}}
   if(p.end_angular_velocity_rad_s)p.end_angular_velocity_rad_s.description='位姿轨迹末端角速度。纯定时 pivot 可使用：非零旋转、零附加平移，方向须与旋转轴同向平行；切向线速度由轨道导出。范数须在最大角速度内。';
   if(p.pivot_m)p.pivot_m.description='世界坐标转动中心，仅用于相对旋转。纯定时转轴可配 end_angular_velocity_rad_s；不得配 end_linear_velocity_m_s 或 target_*。';
  }
 }
 if(capabilities?.zero_force_target_supported){
  gripperGuidance.push(GRIPPER_UNLOAD_GUIDANCE);
  // Keep the shared v2 schema intact for backends without the registered v3 range.
  actionSchema=structuredClone(actionSchema);
  for(const atom of actionSchema.oneOf){
   if(!Object.hasOwn(atom.properties,'gripper_force_per_jaw_n'))continue;
   atom.properties.gripper_force_per_jaw_n={
    type:'number',anyOf:[{const:0},{minimum:0.5,maximum:capabilities.limits.max_gripper_force_per_jaw_n}],
    description:'每爪夹力目标（N），与开度互斥。0 N 是卸力目标，实际接触变化由光学触觉和实测开度判断。'
   };
  }
 }
 const tools=[{name:'observe',description:['读取当前四路RGB/光学触觉、本体状态与公开预算；无深度图或数值深度查询，不推进仿真，也不返回物体真值。',TACTILE_OBSERVATION_GUIDANCE,OBSERVATION_CLOCK_GUIDANCE].join(' '),inputSchema:{type:'object',properties:{},additionalProperties:false}},
  {name:'act_chunk',description:['执行最多两个有序通用原子动作，返回回执和下一观测。',PUBLIC_DECISION_GUIDANCE,PRE_ACTION_SCENE_GUIDANCE,GRASP_CONFIRMATION_GUIDANCE,...gripperGuidance,TCP_FIELD_GUIDANCE,STAGE_TIMING_GUIDANCE,ACTION_RECEIPT_GUIDANCE,MOTION_PLANNING_REJECTION_GUIDANCE].join(' ')+limitsDescription,inputSchema:{type:'object',properties:{
   observation_version:{type:'integer',minimum:0},observation_token:{type:'string'},action_id:{type:'string',minLength:1,maxLength:128},
   actions:{type:'array',minItems:1,maxItems:2,items:actionSchema}},required:['observation_version','observation_token','action_id','actions'],additionalProperties:false}}];
 if(spec.property_mode==='learned')tools.splice(1,0,
  {name:'execute_probe',description:`执行当前任务登记的完整标准试触。按登记顺序 ${taskContract(spec.task).probes.join(' → ')} 逐个调用。封装包含接近、抓取、激励、真实传感采样和收尾；不接受夹力、轨迹、时间网格或动作列表覆盖。等待完整回执后再继续。已完成的同一属性只返回状态，不重新试触；返回新观测不代表主任务已完成。调用前用简短公开文字说明本次测量目的。`,inputSchema:{type:'object',properties:{atom:{type:'string',enum:taskContract(spec.task).probes}},required:['atom'],additionalProperties:false}},
  {name:'predict',description:'所有登记试触完成后调用一次。冻结预测器仅使用本条真实试触传感数据估计物性，返回属性证据和新观测；'+(spec.task==='inhand'?'本任务随后保留准备阶段，由Agent完成契约规定的准备，环境在已执行动作块结束后按原条件自动交接至主任务。':'在同一场景自动进入主任务，')+'不重置机器人、物体或预算。不接收GT、坐标或策略参数，重复调用不重新推理。',inputSchema:{type:'object',properties:{},additionalProperties:false}});
 if(spec.task==='inertia'){
  for(const tool of tools){
   tool.description=forceAwareGuidance(tool.description,spec.task);
   if(tool.name==='observe'||tool.name==='act_chunk')tool.description+=' '+PRIVILEGED_FORCE_GUIDANCE;
   const walk=x=>{if(!x||typeof x!=='object')return;for(const key of Object.keys(x))if(typeof x[key]==='string')x[key]=forceAwareGuidance(x[key],spec.task);else walk(x[key]);};
   walk(tool.inputSchema);
  }
 }
 return tools;
}
function validEnvelope(name,a,spec){
 if(!a||typeof a!=='object'||Array.isArray(a))return false;
 const keys=Object.keys(a).sort().join(',');
 if(name==='execute_probe')return spec.property_mode==='learned'&&keys==='atom'&&taskContract(spec.task).probes.includes(a.atom);
 if(name==='act_chunk')return keys==='action_id,actions,observation_token,observation_version'&&
  Number.isInteger(a.observation_version)&&a.observation_version>=0&&typeof a.observation_token==='string'&&/^[a-f0-9]{32}$/.test(a.observation_token)&&
  typeof a.action_id==='string'&&/^[A-Za-z0-9_-]{1,128}$/.test(a.action_id)&&Array.isArray(a.actions)&&a.actions.length>=1&&a.actions.length<=2&&
  a.actions.every(x=>x&&typeof x==='object'&&!Array.isArray(x)&&['TRACK_TCP','SET_GRIPPER','SET_ACTUATOR','HOLD','STOP'].includes(x.action));
 return keys==='';
}

const GRIPPER_PARAMETERS = new Set([
 'action','gripper_width_m','gripper_force_per_jaw_n','duration_s','gripper_force_ramp_s'
]);

// Check field choice locally. The native executor still validates capabilities,
// numerical bounds, timing, and the complete command before motion.
function gripperParameterIssue(action) {
 if(action.action!=='SET_GRIPPER'&&action.action!=='TRACK_TCP')return null;
 const hasWidth=Object.hasOwn(action,'gripper_width_m');
 const hasForce=Object.hasOwn(action,'gripper_force_per_jaw_n');
 if(hasWidth&&hasForce)return 'conflicting_fields';
 if(Object.hasOwn(action,'gripper_at_fraction')&&!hasWidth)return 'missing_delayed_aperture';
 if(action.action==='SET_GRIPPER'){
  if(!hasWidth&&!hasForce)return 'missing_target_field';
  if(Object.keys(action).some(field=>!GRIPPER_PARAMETERS.has(field)))return 'unknown_field';
 }
 if(Object.hasOwn(action,'gripper_force_ramp_s')&&(!hasForce||!Object.hasOwn(action,'duration_s')))return 'missing_ramp_fields';
 return null;
}

function tcpParameterIssue(action) {
 if(action.action!=='TRACK_TCP')return null;
 const hasRateGoal=Object.hasOwn(action,'target_linear_velocity_m_s')||Object.hasOwn(action,'target_angular_velocity_rad_s');
 if(hasRateGoal){
  if(Object.hasOwn(action,'end_linear_velocity_m_s')||Object.hasOwn(action,'end_angular_velocity_rad_s')||Object.hasOwn(action,'pivot_m'))return 'conflicting_velocity_fields';
  if(!Object.hasOwn(action,'duration_s'))return 'missing_velocity_window';
 }
 const hasDelta=Object.hasOwn(action,'delta_position_m')||Object.hasOwn(action,'delta_rotation_rad');
 if(!Object.hasOwn(action,'target_tcp_wxyz'))return hasDelta?null:'missing_pose_field';
 if(hasDelta||Object.hasOwn(action,'frame')||Object.hasOwn(action,'pivot_m'))return 'conflicting_pose_fields';
 return null;
}

export class PolicyGateway {
 constructor({spec,calibration,invoke,log=async()=>{},terminate=async()=>{},decorate=x=>x}){
  this.spec=validatePolicySpec(spec);this.invoke=invoke;this.log=log;this.terminate=terminate;this.decorate=decorate;
  this.calibration=validateCalibration(calibration);
  this.budget=new DecisionBudget(spec.budget.decision_calls);this.busy=false;this.ended=false;
  this.names=new Set(toolsFor(spec,{}).map(x=>x.name));this.ready=false;this.lastObservation=null;
 }
 async stop(reason,extra={}){this.ended=true;await this.terminate({termination_reason:reason,termination_authority:'harness',physical_goal_success:false,...extra});}
 async call(name,args={}){
  if(this.ended)return publicError('episode_ended');
  if(!this.budget.charge()){await this.stop('decision_budget_exhausted');return publicError('decision_budget_exhausted');}
  // Log before validation: malformed calls are still decision opportunities.
  await this.log({kind:'decision',...this.budget.snapshot()});
  if(this.busy||!this.names.has(name)||!validEnvelope(name,args,this.spec)){
   this.budget.invalid++;await this.log({kind:'invalid_call',...this.budget.snapshot()});return publicError('invalid_arguments');
  }
  // Observe once and validate actual task variant before any physical operation.
  if(name!=='observe'&&!this.ready){this.budget.invalid++;await this.log({kind:'invalid_call',...this.budget.snapshot()});return publicError('stale_observation');}
  if(name==='act_chunk'){
   for(const [actionIndex,action] of args.actions.entries()){
    const tcpIssue=tcpParameterIssue(action);
    const issue=tcpIssue??gripperParameterIssue(action);
    if(!issue)continue;
    const category=tcpIssue?'tcp_pose_parameters':'gripper_parameters';
    const guidance=tcpIssue?TCP_FIELD_GUIDANCE:
     GRIPPER_FIELD_GUIDANCE+' '+GRIPPER_TRANSITION_GUIDANCE+' SET_GRIPPER 还可用 duration_s，以及受支持的 gripper_force_ramp_s。使用力斜坡须同时给出夹力目标和 duration_s。';
    this.budget.invalid++;
    await this.log({kind:'invalid_call',category,issue,action_index:actionIndex,...this.budget.snapshot()});
    return {isError:true,content:[{type:'text',text:JSON.stringify({
     error:'invalid_arguments',
     category,
     issue,
     action_index:actionIndex,
     sent_to_executor:false,
     guidance:guidance+' 按最新观测回执修正后重新提交。'
    })}]};
   }
  }
  this.busy=true;const operation=name==='act_chunk'?'execute':name;
  const request={request_id:crypto.randomUUID().replaceAll('-',''),operation,arguments:args};
  const requestHash=crypto.createHash('sha256').update(JSON.stringify(request)).digest('hex');
  let completed=false;const started=performance.now();
  try{
   await this.log({kind:'intent',request_id:request.request_id,operation,request_sha256:requestHash});
   if(name==='act_chunk')this.budget.action(args.actions.length);
   const value=await this.invoke(request,()=>this.budget.transportPolls++);
   if(value.state!=='complete'||!value.reply)throw Error('Unresolved transport');
   completed=true;
   await this.log({kind:'receipt',request_id:request.request_id,ok:value.reply.ok===true,tool_wait_wall_ms:performance.now()-started,
    timing_includes:'transport, native execution and sensor capture; not pure network time'});
   if(!value.reply.ok){
    const rejection=publicRejection(value.reply.error,{operation,actions:args.actions,calibration:this.calibration,spec:this.spec});
    const diagnostic=JSON.parse(rejection.content[0].text);
    if(diagnostic.execution_status==='not_confirmed'){
     await this.stop('native_rejection_unresolved');
     diagnostic.harness_stopped=true;
     diagnostic.guidance='执行情况未确认；当前会话已停止并保留原记录，禁止重新提交或重放未确认动作。';
     rejection.content[0].text=JSON.stringify(diagnostic);
    }
    return rejection;
   }
   const raw=this.decorate(value.reply.result,operation);
   const previous=this.lastObservation?.observation_version===args.observation_version&&this.lastObservation?.observation_token===args.observation_token?this.lastObservation:null;
   const delivered=publicReply(raw,operation,this.spec,this.budget.snapshot(),this.calibration,args.actions,previous);
   const images=publicImages(value.images,raw,operation);
   if(operation==='observe'){this.ready=true;this.lastObservation=delivered;}
   else if(delivered.next_observation)this.lastObservation=delivered.next_observation;
   const terminal=boundTerminal(raw,operation);
   if(terminal){this.ended=true;await this.terminate(terminal);}
   await this.log({kind:'delivery',operation,...this.budget.snapshot()});
   return {content:[{type:'text',text:JSON.stringify(delivered)},...images.flatMap(({name,...i})=>[{type:'text',text:JSON.stringify({sensor_channel:name})},i])]};
  }catch(error){
   // Unknown execution cannot become a new request, a fresh scene or a new context.
   const kind=completed?'boundary_validation_failed':'transport_unresolved';
   await this.log({kind,request_id:request.request_id,error_class:error.constructor.name});
   await this.stop(kind);return publicError(kind);
  }finally{this.busy=false;}
 }
}
