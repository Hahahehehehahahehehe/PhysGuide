import { createHash } from "node:crypto";
import { appendFile, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { closeBudgetedEpisode, invokeMailbox } from "../transport.mjs";
import { isolatedServer, nativeHttpsProvider } from "./config.mjs";
import { SingleSession } from "./session.mjs";

export async function runCodex({spec, channel, caseDir, host, out, stage, python, policyId, caseId}) {
  const model = "gpt-6.1-sol", effort = "medium";
  const deadline = spec.budget.policy_wall_s == null ? Infinity : Date.now() + spec.budget.policy_wall_s * 1000;
  const timeout = () => Math.max(1, Math.min(720, (deadline - Date.now()) / 1000));
  const calibration = await channel.bootstrapCalibration({
    spec, invoke: request => invokeMailbox(caseDir, request, timeout(), python, host),
    log: row => appendFile(path.join(out, "calibration.jsonl"), JSON.stringify(row) + "\n")
  });
  const initial = channel.initialPolicyInput(spec, calibration);
  const enabled = initial.tools.map(t => t.name);
  const { CONTINUATION } = await import(pathToFileURL(path.join(stage, "harness_v3/prompt.mjs")));
  const workspace = await mkdtemp(path.join(os.tmpdir(), "physguide-thread-"));
  const terminalPath = path.join(out, "terminal.json");
  const calibrationFile = path.join(out, "equipment-static.json");
  const bytes = JSON.stringify(calibration);
  await writeFile(calibrationFile, bytes, {flag:"wx"});
  const env = {
    PHYSGUIDE_POLICY_STAGE:stage, PHYSGUIDE_CASE_DIR:caseDir, PHYSGUIDE_PYTHON:python,
    PHYSGUIDE_SSH_HOST:host ?? "", HARNESS_CALIBRATION_FILE:calibrationFile,
    HARNESS_CALIBRATION_SHA256:createHash("sha256").update(bytes).digest("hex"),
    HARNESS_PROTOCOL_SPEC:JSON.stringify(spec), HARNESS_GATEWAY_LEDGER:path.join(out, "gateway.jsonl"),
    ATOMS_TERMINAL_SIGNAL:terminalPath, ATOMS_EPISODE:path.basename(path.dirname(caseDir)),
    ATOMS_DEADLINE_UNIX:Number.isFinite(deadline) ? String(deadline / 1000) : ""
  };
  const server = {command:process.execPath, args:[fileURLToPath(new URL("./server.mjs", import.meta.url))],
    env, enabled_tools:enabled, required:true, tool_timeout_sec:730, startup_timeout_sec:30,
    default_tools_approval_mode:"approve"};
  const controller = new AbortController();
  let terminal, session, ended, turns = 0, calls = 0;
  async function readTerminal() {
    try { terminal = JSON.parse(await readFile(terminalPath, "utf8")); controller.abort(); }
    catch (e) { if (e.code !== "ENOENT") throw e; }
  }
  const timer = Number.isFinite(deadline) ? setTimeout(() => controller.abort(), Math.max(1, deadline - Date.now())) : null;
  const watcher = setInterval(() => readTerminal().catch(() => controller.abort()), 200);
  try {
    session = new SingleSession({
      config:{...nativeHttpsProvider(), project_doc_max_bytes:0, web_search:"disabled",
        features:{shell_tool:false,plugins:false,apps:false,multi_agent:false,browser_use:false,
          computer_use:false,memories:false,hooks:false,code_mode:false,code_mode_host:true,view_image:false}},
      overrides:isolatedServer(server)
    });
    await session.start({model, effort, cwd:workspace, baseInstructions:initial.instructions,
      developerInstructions:initial.developer_instructions});
    while (!controller.signal.aborted && (spec.budget.assistant_turns == null || turns < spec.budget.assistant_turns)) {
      const turn = await session.turn(turns++ === 0 ? initial.first_message : CONTINUATION, {
        signal:controller.signal, onEvent:async ({method, params}) => {
          const item = params?.item;
          if (item?.type === "mcpToolCall" && (item.server !== "friction" || !enabled.includes(item.tool)))
            throw Error("Unregistered policy tool");
          if (method === "item/completed" && item) {
            if (!["userMessage","agentMessage","reasoning","mcpToolCall","contextCompaction"].includes(item.type))
              throw Error("Unexpected policy capability");
            if (item.type === "mcpToolCall") calls++;
          }
        }
      });
      await readTerminal();
      if (turn.status !== "completed" && !controller.signal.aborted)
        throw Error("The policy provider ended the turn before completion");
    }
  } catch (error) {
    ended = "provider_or_session_failure";
    throw error;
  } finally {
    clearInterval(watcher); clearTimeout(timer);
    await session?.close();
    await readTerminal();
    await rm(workspace, {recursive:true,force:true});
    const summary = {task:spec.task, case_id:caseId, policy_id:policyId, provider:"codex", model, reasoning_effort:effort, budget:spec.budget, assistant_turns:turns,
      tool_calls:calls, terminal:terminal ?? {physical_goal_success:false,
        termination_reason:Date.now() >= deadline ? "policy_wall_budget_exhausted" : ended ?? "assistant_turn_guard_exhausted"}};
    await writeFile(path.join(out, "policy-result.json"), JSON.stringify(summary, null, 2) + "\n");
    const close = await closeBudgetedEpisode(caseDir, summary.terminal, python, host);
    if (close) await writeFile(path.join(out, "supervisor-close.json"), JSON.stringify(close) + "\n");
    console.log(JSON.stringify(summary));
  }
}
