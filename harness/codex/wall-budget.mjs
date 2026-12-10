// Supervisory wall-clock metadata, sampled when a native reply is delivered.
// No physics clocks, observation tokens or action budgets are changed.
import {performance} from 'node:perf_hooks';

export function createWallBudgetFeedback({deadlineUnix,unixMs=Date.now,monotonicMs=()=>performance.now()}){
 if(!Number.isFinite(deadlineUnix)||deadlineUnix<=0)throw Error('Invalid supervisory wall deadline');
 const anchorUnixMs=unixMs(),anchorMonotonicMs=monotonicMs();
 const deadlineMonotonicMs=anchorMonotonicMs+deadlineUnix*1000-anchorUnixMs;
 return (result,operation)=>{
  const observation=operation==='observe'?result:result.next_observation;
  if(!observation||typeof observation!=='object')return result;
  const current=monotonicMs();
  const metadata={remaining_wall_time_s:Math.floor(Math.max(0,deadlineMonotonicMs-current))/1000,
   wall_budget:{deadline_unix:deadlineUnix,observed_unix:(anchorUnixMs+current-anchorMonotonicMs)/1000,
    budget_origin:'verified_native_ready',authority:'harness_supervisor',sampled_at:'tool_reply_delivery',
    includes:'probe, prediction, Agent/provider/RPC waiting, atom execution and observation; not simulation time'}};
  const decorated={...observation,...metadata};
  return operation==='observe'?decorated:{...result,next_observation:decorated};
 };
}
