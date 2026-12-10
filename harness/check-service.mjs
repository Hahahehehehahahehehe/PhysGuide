// Exercise the same two-turn multimodal request format as a live agent episode.
import { randomInt } from "node:crypto";
import { decide, policyService } from "./policy.mjs";

const panels = {
  "red": "iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+aJAAAAS0lEQVR42u3PQQkAAAgAsetfWiP4FgYrsKZeS0BAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEDgsqnc8OJg6Ln3AAAAAElFTkSuQmCC",
  "green": "iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+aJAAAAS0lEQVR42u3PQQkAAAgAsetfWiP4FgYrsJp+ExAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBC4LLjs8OJxKlMxAAAAAElFTkSuQmCC",
  "blue": "iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+aJAAAAS0lEQVR42u3PQQkAAAgAsetfWiP4FgYrsGqeExAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBA4LMf88OL0EKXAAAAAAElFTkSuQmCC",
  "yellow": "iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+aJAAAATElEQVR42u3PMQkAAAwDsPo33UnoPQjEQNLmtQgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgILAcyl+HSEp61MQAAAABJRU5ErkJggg=="
};
const channels = ["camera_head", "camera_wrist", "tactile_left_tactile_rgb", "tactile_right_tactile_rgb"];
const colors = Object.keys(panels);
for (let i = colors.length - 1; i > 0; i--) {
  const j = randomInt(i + 1);
  [colors[i], colors[j]] = [colors[j], colors[i]];
}
const service = policyService();
const next = decide({
  developer_instructions: "Call one tool per response. The four images arrive after read_views.",
  instructions: "Call read_views first. Then call report_colors with the solid color shown for each labeled sensor.",
  first_message: "Inspect the four sensors.",
  tools: [
    { name: "read_views", description: "Read all four images.", inputSchema: {type: "object", properties: {}} },
    { name: "report_colors", description: "Report the visible color of each sensor's image.",
      inputSchema: {type: "object", properties: Object.fromEntries(channels.map(channel =>
        [channel, {type: "string", enum: Object.keys(panels)}])), required: channels, additionalProperties: false} },
  ],
}, Date.now() + 120_000, service);

if ((await next()).name !== "read_views") throw Error("The model must request the images first");
const content = [{type: "text", text: "Four labeled RGB views follow."}];
for (const [i, channel] of channels.entries()) {
  content.push({type: "text", text: JSON.stringify({sensor_channel: channel})},
    {type: "image", mimeType: "image/png", data: panels[colors[i]]});
}
const report = await next({content});
if (report.name !== "report_colors" || !channels.every((name, i) => report.arguments[name] === colors[i])) {
  throw Error("The service did not identify the four labeled images correctly");
}
console.log(`Verified ${service.model}: two tool calls and four correctly identified image channels.`);
