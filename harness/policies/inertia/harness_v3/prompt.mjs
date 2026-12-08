import {VERSION,taskContract} from './tasks.mjs';
import {validateCalibration} from './calibration.mjs';
export const DEFAULT_BUDGET=Object.freeze({decision_calls:128,assistant_turns:128,policy_wall_s:1200,max_actions_per_chunk:2});
export const MEASUREMENT_BUDGET=Object.freeze({decision_calls:null,assistant_turns:null,policy_wall_s:null,max_actions_per_chunk:2});
export const CAPABILITY_RULES='Only the registered robot MCP tools are allowed. Do not use files, shell, web, skills, apps, subagents or other capabilities.';
export const PUBLIC_DECISION_GUIDANCE='每次提交 act_chunk 前，先输出一段简短的公开决策说明：最新观测支持的状态、仍未确认的事项、下一动作的目的。给出可复查的结论和简短依据即可，不展开逐步内部推理。命令已执行、夹力目标已提交或阶段已切换，均不能单独证明已夹住物体；持物判断依据最新相机、光学触觉和实测开度。';
export const GRASP_CONFIRMATION_GUIDANCE='对于需要夹持搬动物体的任务，在提交任何携物位移（包括抬升）之前，必须先根据最新相机图像、两侧光学触觉和实测开度确认目标物体已被稳定夹持。夹持未确认或已发现空抓时，先继续完成或重新建立夹持并重新观察，不得直接提交携物位移。触觉接触斑可能来自桌面等环境；executed、夹力目标已提交、开度受阻或阶段已切换均不构成夹持成功证明。后续位移被 skipped 时，先重新核对夹持证据，不要直接补发。此要求针对携物动作；空载接近、释放后撤离和任务允许的非夹持交互仍按各自语义执行。';
export const PRE_ACTION_SCENE_GUIDANCE='每次提交动作块前，结合最近已交付的公开观测、相机标定、器材尺寸和机器人CAD，核对操作部位定位及整段路径；检查手掌、手指、背板、胶垫/外壳及持物的完整扫掠体，区分允许接触与环境干涉。允许局部遮挡或单路未见，证据充分即可操作，不必追求完整视野；未见的视角不能作为确认依据。RGB不直接给出米制深度，须区分观测、估计和未确认状态；信息不足时先安全空载调整视角，定位未确认不得下降、接触、闭爪或携物。阶段切换、动作执行或TCP到位不代表定位正确或路径安全。动作返回已包含新观测，无需例行重复observe。';
export const TACTILE_OBSERVATION_GUIDANCE='光学触觉反映胶面形变。图案、边界或亮度变化本身不证明接触来自目标物体，也不直接给出数值夹力、稳定夹持或持物裕量；与当前相机图像和实测开度共同解释。';
export const MOTION_READBACK_GUIDANCE='robot.tcp_motion_readback 是由连续机器人自身 TCP 位姿计算、与当前 control_step/time_s 绑定的世界系速度估计，不含物体状态。valid=false 表示样本不足，不能当作零速度。robot_feedback 的 arm_reference_policy 说明命令参考；pose_goal_reached 只检查机器人位姿误差，within_stop_tolerances 只检查实测运动是否进入原速度容差。stationary_reference 不证明已停稳；robot_still_moving 提醒仍有残余运动。executed 仅证明已执行前缀，不证明到位、停稳或夹持。';
export const OBSERVATION_CLOCK_GUIDANCE='clock.time_s 和 clock.control_step 是当前观测的仿真时间与控制步；相邻观测的时间差可由这些已有字段取得。robot_feedback[].duration_executed_s 是动作实际执行时长，不能以请求的 duration_s 或墙钟等待替代。episode.main_elapsed_s 是当前主阶段已用仿真时间，未开始时为 null；budget.remaining_steps 是剩余原生物理步。观察间隔和动作时长由策略在原接口与预算内自行选择。';
export const GRIPPER_FIELD_GUIDANCE =
 'SET_GRIPPER 必须二选一：gripper_width_m 是两指总开度（米），gripper_force_per_jaw_n 是每爪夹力目标（牛顿）。两者填数值，按原字段名提交。TRACK_TCP 可选其中一个。';
export const GRIPPER_CONTACT_MODE_GUIDANCE =
 '通用控制建议：建立或维持接触载荷、夹持物体以及携物运动时，建议使用夹力模式。开度模式主要用于接触前的闭合接近、松爪释放及撤离。开度目标是几何参考，不是接触力目标；遇到物体阻挡后持续减小开度，不能等价于给定夹力。具体夹力目标和切换时机由策略结合光学触觉图像与实测开度自主判断。模式须由指令显式选择，执行器不会按任务或接触状态自动替换模式。';
export const GRIPPER_TRANSITION_GUIDANCE =
 'TRACK_TCP 省略开度和夹力字段时保持原夹爪模式和目标。夹力目标从本段开始生效。开度目标在 gripper_at_fraction 省略或为 0 时立即接管；填正进度时，触发前保持原夹爪模式和目标，触发后才从实测开度切入新的开度轨迹。进度须小于 1。开度接管会退出原夹力参考；胶垫仍受压时，切换可能造成短暂的接触扰动。';
export const GRIPPER_UNLOAD_GUIDANCE =
 '本驱动接受每爪 0 N 或从 0.5 N 到公布上限的夹力目标。需要连续改变接触载荷时，gripper_force_ramp_s 可在力控模式内从已有夹力参考线性过渡到新目标，包含 0 N。用 TRACK_TCP 可在过渡时继续执行手臂轨迹。斜坡时长用仿真秒，按控制步对齐且不超过显式 duration_s。0 N 是卸力目标；根据动作后的两侧光学触觉图像与实测总开度判断实际接触变化。';
export const EXECUTOR_LIMIT_GUIDANCE =
 '夹力参考变化率上限为每爪 200 N/s，默认斜坡 0.4 仿真秒；显式 gripper_force_ramp_s 必须满足 |新目标−本段开始时已有参考| / ramp_s ≤ 200，且按控制步对齐、不超过 duration_s。显式斜坡要求该原子动作执行前已建立力控参考：首次从开度模式切入力控时不能填写 gripper_force_ramp_s，省略该字段使用原默认斜坡；这不是要求额外执行固定动作。默认斜坡时间不等于动作执行窗；短窗口可能仅完成部分响应。已有参考可能仍在过渡，不能直接等同上次请求目标；内部参考与实测力不对策略公开。未接触时先按寻触速度接近，双侧接触后才加载；单侧寻触每指 0.0005 m/s。0 N 只卸力、不会自动张开。已登记参数错误在对应动作写入任何参考之前检查，parameter_rejection 指明未执行的索引；之前已执行的前缀保留，后缀 skipped，不重放前缀。实际物理故障和未知通信异常仍按原保护停止，不伪装为可重试参数错误。';
export const STAGE_TIMING_GUIDANCE =
 '以每次观测的 episode.stage 和 main_elapsed_s 确认当前阶段；提交了用于后续阶段的动作意图，不等于阶段已经切换。对契约声明在动作块后检查交接的任务，该块全部物理步仍属于交接前阶段，准备约束一直有效，块内不会提前打开主阶段窗口。动作返回后才由环境检查交接并更新下一观测；环境不替策略增加保持、卸力、制动或等待动作。';
export const ACTION_DEPENDENCY_GUIDANCE =
 '所有向量与标量必须为有限数；平移、旋转和速度上限约束向量范数，不是每个分量。duration_s 与 gripper_force_ramp_s 必须是 control_dt_s 的整数倍，单动作与整块同时受公布上限和剩余物理步限制。STOP 不带 duration_s 或夹爪字段，必须为块的最后动作，跳过其后缀且保留夹爪意图；它是有限制动，不是状态清零。HOLD 不能改变夹爪模式或目标。SET_ACTUATOR 仅限登记设备，默认一个控制步，保持机器人原参考。动作 ID 只可用于同一请求，禁止复用到不同动作。';
export const ACTION_WINDOW_GUIDANCE =
 'duration_s 以仿真秒计。TRACK_TCP 和夹力 SET_GRIPPER 保留原时间窗规则；独立开度 SET_GRIPPER 若设备声明 minimum_safe_window，则 duration_s 是最短请求窗口，规划器会在原速度限制内延长到安全控制步数，按完整实际时长扣物理预算。未声明该能力时仍保留原窗口规则。TRACK_TCP 耦合开度不自动改时序。普通到点位姿轨迹在窗口内平滑减速，末端速度默认零；显式带速接续按对应规则。原驱动参数和力控寻触速度不因延时而改变。机器人可能因接触阻挡或跟踪滞后仍未到开度目标，回执的 aperture_goal_reached 只比较编码器开度与请求目标，不证明夹住物体；同时核对实际时长、gripper_error_m、实测开度与光学触觉。';
export const GRIPPER_FORCE_MODE_GUIDANCE =
 '正夹力目标是控制指令。首次寻触、双指均未接触时，每指合拢参考速度 0.001 m/s，总开度参考约减少 0.002 m/s（仿真时间）；这是参考，不保证编码器实际按该速度闭合，提高夹力目标也不会加快寻触。接触前的几何接近可使用开度模式，具体目标由策略从图像和公开夹爪几何估计；不能靠持续压小开度强行建立接触。独立夹力 SET_GRIPPER 省略 duration_s 时执行窗为 4 仿真秒，显式短窗允许检查进展，双指接触后才开始调节夹力。回执 aperture_motion 只用本体编码器端点给出起止开度、closing_change_m（正为闭合、负为张开）和相对原开度容差的方向；不提供接触或力真值。夹持尚未确认时，若开度张回或连续基本不变、最新两侧触觉又无可靠目标接触证据，先重新核对定位、对中和模式，不机械重复原样长窗；稳定保持时开度不变可以正常，不能据此判空抓。比较同侧触觉与空载基线的目标接触形变，颜色或矩形背景变化本身不足以确认接触。切换前的触觉不证明切换后的夹持，证据不足保持未确认。命令返回或手臂静止不表示夹力达标或物体已停止。';
export const TCP_FIELD_GUIDANCE =
 'TRACK_TCP 的位姿二选一：target_tcp_wxyz 为世界坐标 [x,y,z,w,qx,qy,qz]。相对位姿用 delta_position_m 或 delta_rotation_rad，也可同时给出两项，frame 可选 world 或 tool。位姿轨迹可用 end_* 指定末端速度；显式速度目标模式用 target_*，须指定 duration_s，位姿仍作为反馈锚点。两组速度字段互斥。只有显式非零 end_* 或 target_* 才授权动作块结束后带速接续。随后 SET_GRIPPER、HOLD、SET_ACTUATOR 的物理执行窗会沿该速度继续推进 TCP 参考，不能把它们当作停车；没有该授权时保持静止手臂参考。后续 TRACK_TCP 从已有速度平滑接入，STOP 请求原有界制动。robot_feedback[].arm_reference_policy 标明静止、块内连续或显式带速参考；这些是命令语义，实际运动仍以观测为准。';
export const MOTION_PLANNING_REJECTION_GUIDANCE='带速接续时，显式位移、时长与末速须同时与前段已有速度兼容；默认末速为零。小转角配较长时窗不一定可行，不能只核对平均速度。motion_path_not_monotone 表示整个动作块在规划阶段被拒绝、零物理步、无动作执行，既有速度和夹爪参考保持；按新本体观测修正未执行块，或显式请求原有界制动，不重放已执行历史。不得把默认末速零理解成先隐式停车。';
export const ACTION_RECEIPT_GUIDANCE =
 'action_receipts 按提交顺序列出动作（action_index 从 0 开始）。executed 仅表示动作运行过，实际步数和时长见 robot_feedback，可能提前结束；不证明到位、夹力达标或夹住物体。开度动作的 completion_error.code=aperture_target_not_reached 表示执行后编码器仍未进入原到位容差，不能当作闭爪完成。skipped 的 reason 说明调度未执行的原因；unconfirmed 表示异常后无法确认，不得重放。拒绝回执的 code/message/details 区分已登记的机器人限速、自身几何预检、字段和生命周期条件；not_started 表示电机动作尚未开始，not_confirmed 时会话停止，须协调原回执，不能盲目重发。不会转发物体真值、实测夹力或私有评分。';
export const IMAGE_NAMES=Object.freeze(['camera_head','camera_wrist','tactile_left_tactile_rgb','tactile_right_tactile_rgb']);
export const OBSERVATION_MANIFEST=Object.freeze({
 profile:'rgb_tactile_proprio_motion_equipment_v3',images:IMAGE_NAMES,
 robot:'实测世界 TCP 位置、姿态和总夹爪开度；基础为 xyz+rot6d+aperture 10 维状态，另提供同源连续本体位姿估计的 TCP 速度及有效性。新协议 Agent/VLA 同享该反馈，旧版10维VLA不会自动获得此字段。',
 history:'当前会话已交付观测及自身提交的指令；不额外读取隐私日志。',
 diagnostics:'仅生命周期、公开预算、指令回执与机器人自身跟踪结果。不是任务进度或接触力真值。',
 excluded:['物体/目标区/障碍的真值坐标','抓取点和释放点答案','solver 接触力与 force_ready','接触/物体速度真值','运行中的私有评分与目标误差','隐藏 E 区间答案表'],
 real_sensor_interpretation:'图像来自RGB相机/光学触觉，TCP/开度来自机器人本体测量。Agent与VLA均不提供头部或腕部深度图、数值深度格、像素深度查询、物体真值坐标或数值接触力。',
 tactile_semantics:TACTILE_OBSERVATION_GUIDANCE,
 timing:OBSERVATION_CLOCK_GUIDANCE,motion_feedback:MOTION_READBACK_GUIDANCE,
 calibration:'开场提供已校验的桌面平面、机器人 CAD/关节/工具尺寸、相机内参和固定安装变换；每次观测提供图像绑定的相机世界外参及设备状态。静态标定变化时停止本条任务，不静默替换。',
 gripper_geometry:'初始观测若有有效空载标定，则在 gripper_geometry_readback 提供两片胶面内侧间距 sensing_gap_m、夹爪中面相对 TCP 沿局部 Y 的有符号偏移 midplane_offset_TCP_local_Y_m，以及抵消该偏移的世界坐标平移量 target_TCP_correction_world_m。单位均为米，只对应同一观测的 TCP 姿态和开度。平移量可加到独立观测得出的期望夹爪中面位置以换算 TCP 目标。控制器不会自动应用；后续夹持仍看触觉和开度。',
 vla_parity:'新协议的 Agent 与 VLA 使用同一开场文本和同一公开观测/动作回执通道，四路RGB/光学触觉图像字节一致，均无场景相机深度信息。旧 VLA 数据与训练权重不会因接口升级自动获得这些输入。'
});
export const PRIVILEGED_FORCE_PROFILE='inertia_tactile_force_privileged_v1';
export const PRIVILEGED_FORCE_GUIDANCE="本轮惯量任务获准使用特权接触力观测 tactile_contact_force：closing_axis_force_N 按 left_tactile/right_tactile 给出两片胶垫接触合力沿当前夹爪闭合轴的投影绝对值，单位N；来自原生FEM接触求解，不是夹力命令目标、电机力或预测值。sample_time_s与age_s描述读数时间；valid=false表示当前不可用，不能当作0N。仅此惯量工程条件开放，不等同于原RGB/触觉公平条件，不改变VLA已有输入。数值力不提供接触对象身份、物体速度或抓持稳定性结论，仍结合图像与本体反馈解释。";
export function observationManifestFor(task){
 if(task!=='inertia')return OBSERVATION_MANIFEST;
 return {...OBSERVATION_MANIFEST,profile:PRIVILEGED_FORCE_PROFILE,
  diagnostics:'生命周期、公开预算、机器人回执，以及本轮明确授权的胶垫数值接触力。',
  excluded:OBSERVATION_MANIFEST.excluded.map(x=>x==='solver 接触力与 force_ready'?'force_ready与内部控制器状态':x),
  real_sensor_interpretation:'RGB、光学触觉和机器人本体输入保留；本轮额外开放原生求解胶垫接触力。无场景深度、物体真值坐标或速度真值。',
  privileged_contact_force:PRIVILEGED_FORCE_GUIDANCE,
  vla_parity:'本条为用户授权的惯量特权观测工程验证；原VLA数据/模型和其他七任务输入不变，不与原公平观测结果混计。'};
}
export function forceAwareGuidance(text,task){
 return task==='inertia'?text.replace('内部参考与实测力不对策略公开。','内部控制参考不对策略公开；本轮额外实测胶垫接触力见特权观测说明。'):text;
}
export function policySpec(task,{propertyMode='ground_truth',budget={}}={}){
 const t=taskContract(task), b={...DEFAULT_BUDGET,...budget};
 if(!['ground_truth','learned'].includes(propertyMode)||Object.keys(b).some(k=>!Object.hasOwn(DEFAULT_BUDGET,k)))throw Error('Unknown policy condition');
 const profiles=[DEFAULT_BUDGET,MEASUREMENT_BUDGET];
 if(!profiles.some(profile=>Object.entries(profile).every(([k,v])=>b[k]===v)))throw Error('Unregistered budget profile');
 if(propertyMode==='learned'&&!t.probes.length)throw Error('No qualified learned-property workflow for this task');
 return {version:VERSION,task,task_variant:t.variant,property_mode:propertyMode,observation_profile:observationManifestFor(task).profile,budget:b};
}
export function validatePolicySpec(s){
 const expected=policySpec(s?.task,{propertyMode:s?.property_mode,budget:s?.budget});
 if(JSON.stringify(Object.keys(s??{}).sort())!==JSON.stringify(Object.keys(expected).sort())||Object.entries(expected).some(([k,v])=>JSON.stringify(s[k])!==JSON.stringify(v)))throw Error('Unregistered protocol spec');
 return expected;
}
export function taskSemantic(task){
 const t=taskContract(task);
 return {task,variant:t.variant,description:t.description,contract:t.contract,
  known_facts:t.facts,facts_provenance:'事先声明的任务/器材参数，非当前场景真值回读；Agent 与新的 VLA 条件应使用相同清单。',physical_priors:t.priors};
}
export function renderPrompt(spec,calibration=null){
 validatePolicySpec(spec);const t=taskContract(spec.task);
 const sections=[
 ['角色与协议','你在一个连续物理场景中闭环执行机器人任务。整个 episode 只使用这一个会话。文字结束不表示任务成功；环境终止后停止调用。成功仍须独立原生 QC。没有重置、换场景、完成声明、任务宏或专用控制器。'],
 ['观测与信息来源',JSON.stringify(observationManifestFor(spec.task))],
 ['场景与机器人标定契约',calibration?JSON.stringify(validateCalibration(calibration)):'[导出模板：启动前须填入该场景实测/登记标定。未填入的模板不能直接运行。]'],
 ['当前任务描述',t.description],
 ['当前任务契约',JSON.stringify(taskSemantic(spec.task))],
 ['属性条件',spec.property_mode==='ground_truth'?
  `这是明确标记的 GT oracle 条件，observe 只额外提供 ${t.properties.join(', ')}。这些属性不是传感器估计，不授权读取其他真值；无试触/预测工具。`:
  `这是 learned 条件：先 observe，在这个会话中按 ${t.probes.join(' → ')} 的登记顺序调用 execute_probe(atom)，全部完成后调用 predict，再用通用原子动作自主完成主任务。环境不会在会话开始前自动执行试触。试触完整封装、不由模型手拼；属性只来自冻结预测器，不提供GT。${spec.task==='inhand'?'predict后先完成任务契约规定的准备，环境在已执行的准备动作块结束后自动开始main计时。':'predict后自动进入主任务，'}不存在begin_main工具，不重新开启SDK会话。`],
 ['通用动作接口','仅 TRACK_TCP、SET_GRIPPER、SET_ACTUATOR、HOLD、STOP；每块最多两个有序动作。单位为米、弧度、仿真秒；TCP 四元数为 wxyz；world/tool 是机器人动作参考系，不提供目标坐标。HOLD 保持现有电机参考；TRACK_TCP 支持位姿目标；SET_GRIPPER 保持已有手臂参考；力参数是自身指令，不代表已测到的接触力。SET_ACTUATOR 只可切换 registered_actuators 中设备的 enabled 状态；commanded_enabled 为命令，effective 为已完成物理间隔的回读，null 表示尚未确认，age_control_steps 表示读数年龄；它不提供力矩或物体稳定性。观察返回 receipt token；动作使用最近 token，动作后自动返回新观察。工具的静态参数范围以开场标定契约和发布接口为准。'],
 ['夹持确认与携物位移',GRASP_CONFIRMATION_GUIDANCE],
 ['动作前场景与路径核对',PRE_ACTION_SCENE_GUIDANCE],
 ['夹爪参数',[GRIPPER_FIELD_GUIDANCE,GRIPPER_CONTACT_MODE_GUIDANCE,GRIPPER_TRANSITION_GUIDANCE,ACTION_WINDOW_GUIDANCE,'显式 duration_s 须对齐公开 control_dt_s。force_command_supported 为 true 时可提交夹力目标。支持力斜坡时，gripper_force_ramp_s 须与夹力目标及 duration_s 一起提交，斜坡时长须不超过动作窗口。',GRIPPER_FORCE_MODE_GUIDANCE,
  ...(calibration?.action_capabilities.zero_force_target_supported?[GRIPPER_UNLOAD_GUIDANCE]:[])].join(' ')],
 ['执行器限制与字段依赖',forceAwareGuidance(EXECUTOR_LIMIT_GUIDANCE,spec.task)+' '+ACTION_DEPENDENCY_GUIDANCE],
 ['TCP 位姿参数',TCP_FIELD_GUIDANCE+' 平移向量为三维米值，旋转向量为三维弧度值。绝对位姿四元数范数误差不得超过 1e-4。frame 和 pivot_m 仅用于相对位姿；tool 轴固定于动作起点，pivot_m 始终是世界坐标。先绕 pivot 旋转再平移；纯定时转轴可配 end_angular_velocity_rad_s，须非零旋转、零附加平移、角速度与旋转轴同向平行，切向线速度由轨道导出；不可配 end_linear_velocity_m_s 或 target_*。'],
 ['动作执行回执',ACTION_RECEIPT_GUIDANCE+' '+MOTION_PLANNING_REJECTION_GUIDANCE],
 ['生命周期',(spec.property_mode==='ground_truth'?'当前GT条件仅有 observe 和 act_chunk；属性直接声明，无试触或预测。':'当前learned条件统一使用 observe、execute_probe、predict、act_chunk 四个工具。试触和预测由Agent调用；主动作必须在predict成功后开始。重复已完成阶段只查询回执，不重演物理或重算预测。')+' 环境按原准备交接条件自动切换阶段并开始相应计时；阶段切换不证明持物成功，不重置场景与预算。'+STAGE_TIMING_GUIDANCE+(t.contract.main_entry??'')],
 ['公开决策记录',PUBLIC_DECISION_GUIDANCE],
 ['预算与终止',spec.budget.policy_wall_s===null?'本轮记录累计墙钟、工具决策和回合数，不以这些累计值截断任务。每块最多两个动作，原生物理步数和任务时间窗有效。断流且执行状态不明时禁止重放动作。':`统一上限 ${spec.budget.decision_calls} 次模型工具决策（包含观察、无效参数和阶段调用），每块最多 ${spec.budget.max_actions_per_chunk} 个动作；原生物理步数及时间窗不变。自动返回观测和同一请求的通信轮询不另扣次数。原 ${spec.budget.policy_wall_s} 秒累计墙钟保留为独立总时限，包含推理、通信和执行，不能等同动作次数。自然文本回复受独立 ${spec.budget.assistant_turns} 回合保护上限约束。断流且执行状态不明时禁止重放动作，预算和场景均不重启。`]
 ];
 return sections.map(([name,body])=>`【${name}】\n${body}`).join('\n\n');
}
export const CONTINUATION='继续同一会话中的同一物理任务。全部已交付历史和原累计预算有效；沿用最新观测回执，不重放已提交操作，不重建场景。';
