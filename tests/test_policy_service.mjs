import assert from "node:assert/strict";
import {execFileSync} from "node:child_process";
import {once} from "node:events";
import {mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync} from "node:fs";
import {tmpdir} from "node:os";
import {join} from "node:path";
import {createServer} from "node:http";
import {test} from "node:test";
import {fileURLToPath} from "node:url";
import {decide} from "../harness/policy.mjs";

test("reject a mismatched simulator ID before contacting a policy", () => {
  const cli = fileURLToPath(new URL("../harness/cli.mjs", import.meta.url));
  const root = mkdtempSync(join(tmpdir(), "physguide-test-"));
  try {
    mkdirSync(join(root, "case"));
    writeFileSync(join(root, "execution-host.json"), JSON.stringify({
      task: "com", case_id: "ale61-com-001-c8aae575",
    }));
    assert.throws(() => execFileSync(process.execPath, [cli, "run", "com", "--case", "ale61-com-002-17e9680b",
      "--case-dir", join(root, "case"), "--policy", "codex", "--out", join(root, "policy")],
      {stdio: "pipe"}), /Policy and simulator case differ/);
  } finally {
    rmSync(root, {recursive:true, force:true});
  }
});

test("the public CLI selects the formal budget for each released case", () => {
  const cli = fileURLToPath(new URL("../harness/cli.mjs", import.meta.url));
  const profiles = new URL("../simulator/profiles/", import.meta.url);
  const describe = (...args) => JSON.parse(execFileSync(process.execPath, [cli, "describe", ...args], {encoding: "utf8"}));
  for (const file of readdirSync(profiles)) {
    const profile = JSON.parse(readFileSync(new URL(file, profiles), "utf8"));
    const result = describe(profile.task, "--case", profile.case_id);
    assert.equal(result.policy_id, profile.policy_id);
    assert.equal(result.spec.property_mode, "learned");
    assert.deepEqual(result.spec.budget, {
      decision_calls: null, assistant_turns: null, policy_wall_s: null, max_actions_per_chunk: 2,
    });
  }
  assert.deepEqual(describe("friction", "--budget", "bounded").spec.budget, {
    decision_calls: 128, assistant_turns: 128, policy_wall_s: 1200, max_actions_per_chunk: 2,
  });
});

test("Chat adapter keeps each camera or tactile image next to its label", async () => {
  const requests = [];
  const server = createServer(async (req, res) => {
    let body = "";
    for await (const chunk of req) body += chunk;
    requests.push(JSON.parse(body));
    const call = {id: "call-" + requests.length, type: "function",
      function: {name: "observe", arguments: "{}"}};
    res.writeHead(200, {"Content-Type": "application/json"});
    res.end(JSON.stringify({choices: [{message: {tool_calls: [call]}}]}));
  });
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  try {
    const next = decide({developer_instructions: "", instructions: "Inspect images", first_message: "Start",
      tools: [{name: "observe", inputSchema: {type: "object"}}]}, Infinity,
      {model: "local", url: `http://127.0.0.1:${server.address().port}/v1/chat/completions`});
    assert.equal((await next()).name, "observe");
    const channels = ["camera_head", "camera_wrist", "tactile_left_tactile_rgb", "tactile_right_tactile_rgb"];
    const content = [{type: "text", text: "live receipt"}];
    for (const name of channels) {
      content.push({type: "text", text: name}, {type: "image", mimeType: "image/png", data: Buffer.from(name).toString("base64")});
    }
    await next({content});
    const {messages, model, tool_choice, parallel_tool_calls} = requests[1];
    assert.deepEqual([model, tool_choice, parallel_tool_calls], ["local", "required", false]);
    assert.deepEqual(messages.at(-2), {role: "tool", tool_call_id: "call-1", content: "live receipt"});
    assert.equal(messages.at(-1).role, "user");
    const views = messages.at(-1).content;
    assert.equal(views.length, 8);
    for (const [i, name] of channels.entries()) {
      assert.equal(views[2*i].text, name);
      assert.equal(views[2*i+1].image_url.url, "data:image/png;base64," + Buffer.from(name).toString("base64"));
    }
  } finally {
    server.close();
  }
});
