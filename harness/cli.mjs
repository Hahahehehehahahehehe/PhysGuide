import { createHash } from "node:crypto";
import { spawn } from "node:child_process";
import { appendFile, mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { createInterface } from "node:readline";
import { fileURLToPath, pathToFileURL } from "node:url";
import { parseArgs } from "node:util";

const here = path.dirname(fileURLToPath(import.meta.url));
const load = async (file) => JSON.parse(await readFile(file, "utf8"));
const args = parseArgs({ allowPositionals: true, options: {
  case: { type: "string" }, "case-dir": { type: "string" }, out: { type: "string" },
  python: { type: "string", default: "python" }, prompt: { type: "boolean" },
}});
const [mode, task] = args.positionals;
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

function invoke(caseDir, request, timeout) {
  return new Promise((resolve, reject) => {
    const child = spawn(args.values.python, [path.join(here, "mailbox.py"), caseDir, "--timeout", String(timeout)],
                        { stdio: ["pipe", "pipe", "inherit"] });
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

async function run(spec, channel) {
  if (!args.values["case-dir"] || !args.values.out) throw Error("run requires --case-dir and --out");
  const out = path.resolve(args.values.out);
  const caseDir = path.resolve(args.values["case-dir"]);
  await mkdir(out);
  const log = record => appendFile(path.join(out, "gateway.jsonl"), JSON.stringify(record) + "\n");
  const deadline = Date.now() + spec.budget.policy_wall_s * 1000;
  const rpc = request => invoke(caseDir, request, Math.min(720, Math.max(1, (deadline - Date.now()) / 1000)));
  const calibration = await channel.bootstrapCalibration({ spec, invoke: rpc, log });
  let terminal;
  const gateway = new channel.VlaPolicyChannel({ spec, calibration, invoke: rpc, log,
    terminate: async result => { terminal = result; } });
  const { decide } = await import("./policy.mjs");
  const next = decide(gateway.initial, deadline);
  let result;
  let turn = 0;
  while (!terminal && turn < spec.budget.assistant_turns && Date.now() < deadline) {
    const action = await next(result);
    if (Date.now() >= deadline) break;
    turn += 1;
    result = await gateway.gateway.call(action.name, action.arguments);
  }
  terminal ??= { physical_goal_success: false, termination_reason:
    Date.now() >= deadline ? "policy_wall_budget_exhausted" : "assistant_turn_budget_exhausted" };
  const summary = { task, policy_id: policy, profile, assistant_turns: turn, terminal };
  await writeFile(path.join(out, "policy-result.json"), JSON.stringify(summary, null, 2) + "\n");
  console.log(JSON.stringify(summary, null, 2));
}

try {
  await materialize();
  const module = name => import(pathToFileURL(path.join(stage, "harness_v3", name + ".mjs")));
  const { policySpec, renderPrompt, taskSemantic } = await module("prompt");
  const spec = policySpec(task, { propertyMode: "learned" });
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
