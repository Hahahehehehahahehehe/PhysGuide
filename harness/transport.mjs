import {spawn} from 'node:child_process';
import {readFileSync} from 'node:fs';
import {fileURLToPath} from 'node:url';

// The policy gateway can exhaust its budget while the simulator still awaits
// another command. The historical supervisor closes that mailbox explicitly.
export async function closeBudgetedEpisode(caseDir, terminal, python, host) {
  const reasons = {
    native_control_step_budget_exhausted: "native_control_step_budget_exhausted",
    public_chunk_budget_exhausted: "public_chunk_budget_exhausted",
    decision_budget_exhausted: "Agent_decision_budget_exhausted",
    assistant_turn_guard_exhausted: "Agent_decision_budget_exhausted",
    assistant_turn_budget_exhausted: "Agent_decision_budget_exhausted",
    policy_service_error: "policy_service_error",
    provider_or_session_failure: "provider_or_session_failure",
    native_rejection_unresolved: "native_rejection_unresolved",
    policy_wall_budget_exhausted: "Agent_wall_budget_exhausted",
  };
  if (terminal.terminated || terminal.physical_goal_success || !Object.hasOwn(reasons, terminal.termination_reason)) return;
  const reason = reasons[terminal.termination_reason];
  const request = {request_id: "supervisor-budget-close", operation: "abort", arguments: {reason}};
  // The native loop finishes the current physical action before reading abort.
  const result = await invokeMailbox(caseDir, request, 720, python, host);
  if (!result.already_ended && !result.reply?.ok) throw Error("Native worker rejected the supervisor close");
  return result;
}

export function invokeMailbox(caseDir, request, timeout, python, host) {
  return new Promise((resolve, reject) => {
    const mailbox = fileURLToPath(new URL('./mailbox.py', import.meta.url));
    let executable = python;
    let args = [mailbox, caseDir, '--timeout', String(timeout)];
    if (host) {
      if (!/^[a-zA-Z0-9][a-zA-Z0-9_.@-]*$/.test(host) || !caseDir.startsWith('/'))
        throw Error('SSH requires a host alias and an absolute simulator case path');
      const quote = s => "'" + s.replaceAll("'", "'\\''") + "'";
      // Send the checked-out mailbox implementation without installing it remotely.
      args = ['-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', '--', host,
        [python, '-c', readFileSync(mailbox, 'utf8'), caseDir, '--timeout', String(timeout)].map(quote).join(' ')];
      executable = 'ssh';
    }
    const child = spawn(executable, args, {windowsHide:true, stdio:['pipe','pipe','inherit']});
    const chunks = [];
    child.on("error", reject);
    child.stdout.on("data", chunk => chunks.push(chunk));
    child.on("close", code => {
      if (code !== 0) return reject(Error("Native mailbox did not return a verified receipt"));
      try { resolve(JSON.parse(Buffer.concat(chunks).toString())); } catch (e) { reject(e); }
    });
    child.stdin.on("error", reject);
    child.stdin.end(JSON.stringify(request));
  });
}
