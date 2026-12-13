import { createHash } from "node:crypto";
import { closeBudgetedEpisode, invokeMailbox } from "./transport.mjs";
import { decide, policyService } from "./policy.mjs";
import { appendFile, mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { parseArgs } from "node:util";

const here = path.dirname(fileURLToPath(import.meta.url));
const load = async (file) => JSON.parse(await readFile(file, "utf8"));
const args = parseArgs({ allowPositionals: true, options: {
  policy: { type: "string" }, "ssh-host": { type: "string" },
  case: { type: "string" }, "case-dir": { type: "string" }, out: { type: "string" },
  python: { type: "string", default: "python" }, prompt: { type: "boolean" },
  budget: { type: "string", default: "paper" },
}});
const [mode, task] = args.positionals;
if (!["paper", "bounded"].includes(args.values.budget)) throw Error("--budget must be paper or bounded");
if (!["describe", "run"].includes(mode) || !task || args.positionals.length !== 2) {
  throw Error("Usage: node harness/cli.mjs describe TASK [--case ID] [--prompt] | run TASK --case-dir DIR --out NEW_DIR [--case ID]");
}
const pins = await load(path.join(here, "profiles.json"));
let policy = pins.defaults[task];
if (!policy) throw Error("Unknown task: " + task);
if (args.values.case) {
  const text = await readFile(path.join(here, "../benchmarks/physvarbench/evaluation-cases.jsonl"), "utf8");
  const row = text.trim().split("\n").map(JSON.parse).find(r => r.id === args.values.case);
  if (row?.task !== task) throw Error("Case ID and task do not match");
  policy = row.policy_id;
}
const profile = pins.policies[policy];
const stage = await mkdtemp(path.join(os.tmpdir(), "physguide-policy-"));

async function materialize() {
  for (const [name, pin] of Object.entries(pins.profiles[profile])) {
    const source = await readFile(path.join(here, pin.file));
    if (createHash("sha256").update(source).digest("hex") !== pin.sha256) throw Error("Changed policy module: " + name);
    const target = path.join(stage, name);
    await mkdir(path.dirname(target), { recursive: true });
    await writeFile(target, source);
  }
}

async function run(spec, channel) {
  if (!args.values["case-dir"] || !args.values.out) throw Error("run requires --case-dir and --out");
  const out = path.resolve(args.values.out);
  const host = args.values["ssh-host"];
  const caseDir = host ? args.values["case-dir"] : path.resolve(args.values["case-dir"]);
  const provider = args.values.policy ?? (process.env.PHYSGUIDE_CHAT_URL ? "chat" : "codex");
  if (!["codex","chat"].includes(provider)) throw Error("Use --policy codex or --policy chat");
  const service = provider === "chat" ? policyService() : undefined;
  const binding = await invokeMailbox(caseDir, {operation: "check_launch_identity"}, 30, args.values.python, host);
  if (binding.task !== task || (args.values.case && binding.case_id !== args.values.case)
      || (binding.policy_id && binding.policy_id !== policy))
    throw Error("Policy and simulator case differ. Use the same task and --case on both hosts.");
  await mkdir(path.dirname(out), { recursive: true });
  await mkdir(out);
  const log = record => appendFile(path.join(out, "gateway.jsonl"), JSON.stringify(record) + "\n");
  if (provider === "codex") {
    const {runCodex} = await import("./codex/run.mjs");
    return runCodex({spec, channel, caseDir, host, out, stage, python: args.values.python, policyId: policy,
      caseId: binding.case_id});
  }
  const deadline = spec.budget.policy_wall_s == null ? Infinity : Date.now() + spec.budget.policy_wall_s * 1000;
  const rpc = request => invokeMailbox(caseDir, request, Math.min(720, Math.max(1, (deadline - Date.now()) / 1000)), args.values.python, host);
  const calibration = await channel.bootstrapCalibration({ spec, invoke: rpc, log });
  let terminal;
  const gateway = new channel.VlaPolicyChannel({ spec, calibration, invoke: rpc, log,
    terminate: async result => { terminal = result; } });
  const next = decide(gateway.initial, deadline, service);
  let result;
  let turn = 0;
  let serviceError;
  while (!terminal && turn < (spec.budget.assistant_turns ?? Infinity) && Date.now() < deadline) {
    let action;
    try {
      action = await next(result);
    } catch (error) {
      serviceError = error;
      terminal = { physical_goal_success: false, termination_reason:
        Date.now() >= deadline ? "policy_wall_budget_exhausted" : "policy_service_error" };
      break;
    }
    if (Date.now() >= deadline) break;
    turn += 1;
    result = await gateway.gateway.call(action.name, action.arguments);
  }
  terminal ??= { physical_goal_success: false, termination_reason:
    Date.now() >= deadline ? "policy_wall_budget_exhausted" : "assistant_turn_budget_exhausted" };
  const summary = { task, case_id: binding.case_id, policy_id: policy, profile, provider: "chat", model: service.model, budget: spec.budget, assistant_turns: turn, terminal };
  await writeFile(path.join(out, "policy-result.json"), JSON.stringify(summary, null, 2) + "\n");
  const close = await closeBudgetedEpisode(caseDir, terminal, args.values.python, host);
  if (close) await writeFile(path.join(out, "supervisor-close.json"), JSON.stringify(close) + "\n");
  if (serviceError) throw serviceError;
  console.log(JSON.stringify(summary, null, 2));
}

try {
  await materialize();
  const module = name => import(pathToFileURL(path.join(stage, "harness_v3", name + ".mjs")));
  const { policySpec, renderPrompt, taskSemantic, MEASUREMENT_BUDGET, DEFAULT_BUDGET } = await module("prompt");
  const budget = args.values.budget === "paper" ? MEASUREMENT_BUDGET : DEFAULT_BUDGET;
  const spec = policySpec(task, { propertyMode: "learned", budget });
  if (mode === "describe") {
    const { toolsFor } = await module("gateway");
    const schema = await load(path.join(stage, "agent_harness/agent_tools_v2.schema.json"));
    const result = { task, policy_id: policy, profile, spec, semantics: taskSemantic(task),
                     tools: toolsFor(spec, schema).map(t => t.name) };
    if (args.values.prompt) result.prompt_template = renderPrompt(spec);
    console.log(JSON.stringify(result, null, 2));
  } else {
    await run(spec, await module("channel"));
  }
} finally {
  await rm(stage, { recursive: true, force: true });
}
