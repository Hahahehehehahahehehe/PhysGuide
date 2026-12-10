import assert from "node:assert/strict";
import {once} from "node:events";
import {createServer} from "node:http";
import {test} from "node:test";
import {decide} from "../harness/policy.mjs";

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
