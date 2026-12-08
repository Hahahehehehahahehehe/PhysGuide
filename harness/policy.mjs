// A single-session Chat Completions adapter for the public tool interface.
export function decide(initial, deadline) {
  const url = process.env.PHYSGUIDE_CHAT_URL;
  const model = process.env.PHYSGUIDE_MODEL;
  if (!url || !model) throw Error("Set PHYSGUIDE_CHAT_URL and PHYSGUIDE_MODEL to a multimodal tool-calling deployment");
  const messages = [
    { role: "system", content: initial.developer_instructions + "\n" + initial.instructions },
    { role: "user", content: initial.first_message },
  ];
  const tools = initial.tools.map(t => ({ type: "function", function:
    { name: t.name, description: t.description, parameters: t.inputSchema } }));
  let previous;
  return async function next(result) {
    if (result) {
      const text = result.content.filter(item => item.type === "text").map(item => item.text).join("\n");
      messages.push({ role: "tool", tool_call_id: previous.id, content: text });
      const images = result.content.filter(item => item.type === "image");
      if (images.length) messages.push({ role: "user", content: images.map(i => ({
        type: "image_url", image_url: { url: "data:" + i.mimeType + ";base64," + i.data },
      })) });
    }
    const headers = { "Content-Type": "application/json" };
    if (process.env.PHYSGUIDE_API_KEY) headers.Authorization = "Bearer " + process.env.PHYSGUIDE_API_KEY;
    const response = await fetch(url, { method: "POST", headers,
      body: JSON.stringify({ model, messages, tools, tool_choice: "required", parallel_tool_calls: false }),
      signal: AbortSignal.timeout(Math.max(1, Math.floor(deadline - Date.now()))),
    });
    if (!response.ok) throw Error("Policy service returned HTTP " + response.status);
    const message = (await response.json()).choices?.[0]?.message;
    if (message?.tool_calls?.length !== 1) throw Error("Policy must return exactly one tool call");
    previous = message.tool_calls[0];
    messages.push({ role: "assistant", content: message.content ?? null, tool_calls: [previous] });
    return { name: previous.function.name, arguments: JSON.parse(previous.function.arguments) };
  };
}
