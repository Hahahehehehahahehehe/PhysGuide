// Episode control, independent of SDK/provider IO. All budgets are cumulative.
export async function runEpisodePolicy({runTurn,getTerminal,createContext,deadlineMs,maxTurns=128,now=Date.now,retryWait=ms=>new Promise(resolve=>setTimeout(resolve,ms))}){
 if(!Number.isFinite(deadlineMs)||!Number.isInteger(maxTurns)||maxTurns<1||maxTurns>128)throw Error('Invalid bounded Agent episode budget');
 let started=0,completed=0,capacityRetries=0;const usage={};
 const finish=(termination_reason,terminal=null,error=null)=>({termination_reason,terminal,error,
  sdk_turns_started:started,sdk_turns_completed:completed,provider_capacity_retries:capacityRetries,usage});
 async function stopped(){
  const terminal=await getTerminal();
  if(terminal)return finish(terminal.termination_reason??(terminal.physical_goal_success?'environment_success':'execution_failed'),terminal);
  if(now()>=deadlineMs)return finish('Agent_wall_budget_exhausted');
  return null;
 }
 while(true){
  const before=await stopped();if(before)return before;
  if(started>=maxTurns)return finish('Agent_decision_budget_exhausted');
  const index=started++;
  let result;
  try{result=await runTurn(index,createContext?await createContext(index):undefined);}
  catch(e){
   const terminal=await stopped();if(terminal)return terminal;
   const delay=[5000,15000,30000][capacityRetries];
   if(e.safe_provider_retry===true&&/Selected model is at capacity/i.test(e.message)&&delay&&now()+delay<deadlineMs){
    capacityRetries++;await retryWait(delay);continue;
   }
   return finish('Agent_SDK_failure',null,e.message);
  }
  if(result.completed){
   completed++;
   for(const [key,value] of Object.entries(result.usage??{})){
    if(Number.isFinite(value))usage[key]=(usage[key]??0)+value;
   }
  }
  const after=await stopped();if(after)return after;
  if(!result.completed)return finish('Agent_SDK_stream_incomplete',null,'Agent stream ended without turn.completed');
  // A completed assistant reply does not terminate a physical episode.
  // Continue the physical episode under the unchanged deadline and turn cap.
  // Ephemeral SDK threads have no saved rollout to resume; the caller creates
  // a fresh policy context and observes the same live environment each turn.
 }
}

export function boundTerminal(result,operation){
 if(result.terminated||result.failed)return {terminated:true,
  termination_reason:result.termination_reason??'execution_failed',
  physical_goal_success:result.physical_goal_success===true,failed:result.failed===true,
  termination_authority:'environment'};
 const observation=operation==='observe'?result:result.next_observation;
 if(!observation)return null;
 let reason=null;
 if(Number.isFinite(observation.remaining_steps)&&observation.remaining_steps<=0)reason='native_control_step_budget_exhausted';
 else if(Number.isFinite(observation.remaining_decisions)&&observation.remaining_decisions<=0)reason='public_chunk_budget_exhausted';
 return reason?{terminated:false,termination_reason:reason,physical_goal_success:false,failed:false,
  termination_authority:'harness_budget'}:null;
}
