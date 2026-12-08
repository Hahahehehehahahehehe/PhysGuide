// One public information path for both policy families. No raw native object
// is passed to a consumer; consumers receive the same complete text/image blocks.
import crypto from 'node:crypto';
import {readFileSync} from 'node:fs';
import {calibrationFromObservation,validateCalibration,digest} from './calibration.mjs';
import {publicObservation,publicImages} from './boundary.mjs';
import {renderPrompt,validatePolicySpec,CAPABILITY_RULES} from './prompt.mjs';
import {PolicyGateway,toolsFor} from './gateway.mjs';
const actionSchema=JSON.parse(readFileSync(new URL('../agent_harness/agent_tools_v2.schema.json',import.meta.url),'utf8'));
export async function bootstrapCalibration({spec,invoke,log=async()=>{}}){
 validatePolicySpec(spec);
 const request={request_id:crypto.randomUUID().replaceAll('-',''),operation:'observe',arguments:{}};
 await log({kind:'calibration_read_intent',request_id:request.request_id,request_sha256:digest(request),read_only:true});
 const response=await invoke(request);
 if(response.state!=='complete'||response.reply?.ok!==true)throw Error('Calibration capture unresolved');
 const raw=response.reply.result,calibration=calibrationFromObservation(raw,spec);
 publicObservation(raw,spec,{},calibration);publicImages(response.images,raw,'observe');
 if(raw.terminated||raw.failed)throw Error('Cannot start policy on ended scene');
 await log({kind:'calibration_read_complete',request_id:request.request_id,calibration_id:calibration.calibration_id,
  agent_decisions_charged:0,physics_advanced:false,wall_time_still_charged:true});
 // No images, raw truth or stale first-observation token persisted by bootstrap.
 return calibration;
}
export function initialPolicyInput(spec,calibration){
 validateCalibration(calibration);
 return {protocol:spec.version,calibration_id:calibration.calibration_id,instructions:renderPrompt(spec,calibration),
  developer_instructions:CAPABILITY_RULES,tools:toolsFor(spec,actionSchema,calibration),
  first_message:'读取当前观测，按任务契约开始本条任务。'};
}
export class VlaPolicyChannel {
 constructor(options){
  this.gateway=new PolicyGateway(options);
  this.initial=initialPolicyInput(options.spec,options.calibration);
 }
 // This is the mandatory new-protocol VLA ingress, not the legacy 10-D-only
 // preprocessing route. Preserve all content blocks and the opening contract.
 async observe(){return this.gateway.call('observe',{});}
 async executeProbe(atom){return this.gateway.call('execute_probe',{atom});}
 async predict(){return this.gateway.call('predict',{});}
 async actChunk(args){return this.gateway.call('act_chunk',args);}
}
