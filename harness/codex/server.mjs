import {Server} from '@modelcontextprotocol/sdk/server/index.js';
import {StdioServerTransport} from '@modelcontextprotocol/sdk/server/stdio.js';
import {CallToolRequestSchema,ListToolsRequestSchema} from '@modelcontextprotocol/sdk/types.js';
import {readFile,writeFile,rename,appendFile} from 'node:fs/promises';
import {fileURLToPath} from 'node:url';
import crypto from 'node:crypto';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {invokeMailbox} from '../transport.mjs';
import {createWallBudgetFeedback} from './wall-budget.mjs';

const root=process.env.PHYSGUIDE_POLICY_STAGE;
const moduleUrl=name=>pathToFileURL(path.join(root,'harness_v3',name+'.mjs'));
const {PolicyGateway,toolsFor}=await import(moduleUrl('gateway'));
const {validatePolicySpec}=await import(moduleUrl('prompt'));
const {validateCalibration}=await import(moduleUrl('calibration'));
const spec=validatePolicySpec(JSON.parse(process.env.HARNESS_PROTOCOL_SPEC));
const calibrationBytes=await readFile(process.env.HARNESS_CALIBRATION_FILE);
if(crypto.createHash('sha256').update(calibrationBytes).digest('hex')!==process.env.HARNESS_CALIBRATION_SHA256)throw Error('Calibration changed');
const calibration=validateCalibration(JSON.parse(calibrationBytes));
const logFile=process.env.HARNESS_GATEWAY_LEDGER;
// Exclusive create: an MCP crash may not reset its counter or replay pending operations.
await writeFile(logFile,JSON.stringify({kind:'start',episode:process.env.ATOMS_EPISODE,spec})+'\n',{flag:'wx'});
const log=record=>appendFile(logFile,JSON.stringify({unix_ms:Date.now(),...record})+'\n');
const terminate=async value=>{const p=process.env.ATOMS_TERMINAL_SIGNAL;await writeFile(p+'.tmp',JSON.stringify(value));await rename(p+'.tmp',p);};
const invoke=request=>invokeMailbox(process.env.PHYSGUIDE_CASE_DIR,request,
  process.env.ATOMS_DEADLINE_UNIX ? Math.max(1,Math.min(720,Number(process.env.ATOMS_DEADLINE_UNIX)-Date.now()/1000)) : 720,
  process.env.PHYSGUIDE_PYTHON,process.env.PHYSGUIDE_SSH_HOST);
const actionSchema=JSON.parse(await readFile(path.join(root,'agent_harness','agent_tools_v2.schema.json'),'utf8'));
// Schema descriptions are interface semantics; never add per-task recipes here.
if(spec.budget.policy_wall_s===null&&process.env.ATOMS_DEADLINE_UNIX!=='')throw Error('Unexpected deadline for measurement');
const decorate=spec.budget.policy_wall_s===null?(value=>value):createWallBudgetFeedback({deadlineUnix:Number(process.env.ATOMS_DEADLINE_UNIX)});
const gateway=new PolicyGateway({spec,calibration,invoke,log,terminate,decorate});
const server=new Server({name:'univtac-policy-boundary',version:'3.1.0'},{capabilities:{tools:{}}});
server.setRequestHandler(ListToolsRequestSchema,async()=>({tools:toolsFor(spec,actionSchema,calibration)}));
server.setRequestHandler(CallToolRequestSchema,async request=>{
 try{return await gateway.call(request.params.name,request.params.arguments??{});}
 catch{await terminate({termination_reason:'gateway_failure',physical_goal_success:false});return {isError:true,content:[{type:'text',text:'Policy gateway unavailable; do not replay operations.'}]};}
});
await server.connect(new StdioServerTransport());
