// A single-session Chat Completions adapter for the public tool interface.
export function policyService() {
  const url = process.env.PHYSGUIDE_CHAT_URL;
  const model = process.env.PHYSGUIDE_MODEL;
  if (!url || !model) throw Error("Set PHYSGUIDE_CHAT_URL and PHYSGUIDE_MODEL to a multimodal tool-calling deployment");
  if (!["http:", "https:"].includes(new URL(url).protocol)) throw Error("The policy endpoint must use HTTP or HTTPS");
  return { url, model, apiKey: process.env.PHYSGUIDE_API_KEY };
}

export function decide(initial, deadline, {url, model, apiKey} = policyService()) {
  const messages = [
    { role: "system", content: initial.developer_instructions + "\n" + initial.instructions },
    { role: "user", content: initial.first_message },
  ];
  const tools = initial.tools.map(t => ({ type: "function", function:
    { name: t.name, description: t.description, parameters: t.inputSchema } }));
  let previous;
  return async function next(result) {
    if (result) {
      // The gateway returns a receipt followed by alternating sensor names and images.
      const [receipt, ...views] = result.content;
      messages.push({ role: "tool", tool_call_id: previous.id, content: receipt.text });
      if (views.length) messages.push({ role: "user", content: views.map(item => item.type === "text"
        ? { type: "text", text: item.text }
        : { type: "image_url", image_url: { url: "data:" + item.mimeType + ";base64," + item.data } }) });
    }
    const headers = { "Content-Type": "application/json" };
    if (apiKey) headers.Authorization = "Bearer " + apiKey;
    const response = await fetch(url, { method: "POST", headers,
      body: JSON.stringify({ model, messages, tools, tool_choice: "required", parallel_tool_calls: false }),
      signal: Number.isFinite(deadline) ? AbortSignal.timeout(Math.max(1, Math.floor(deadline - Date.now()))) : undefined,
    });
    if (!response.ok) throw Error("Policy service returned HTTP " + response.status);
    const message = (await response.json()).choices?.[0]?.message;
    if (message?.tool_calls?.length !== 1) throw Error("Policy must return exactly one tool call");
    previous = message.tool_calls[0];
    if (!previous.id || !previous.function?.name || typeof previous.function.arguments !== "string") {
      throw Error("Policy service returned a malformed function call");
    }
    messages.push({ role: "assistant", content: message.content ?? null, tool_calls: [previous] });
    return { name: previous.function.name, arguments: JSON.parse(previous.function.arguments) };
  };
}
