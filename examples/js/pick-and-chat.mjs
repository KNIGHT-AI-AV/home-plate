// Example: use the best local model for chat if this machine has one, and fall back if not.
//
//   (install Home Plate first: https://homeplate-app.pages.dev/install)
//   npm install https://homeplate-app.pages.dev/download/homeplate-js.tgz
//   node pick-and-chat.mjs "Write a haiku about home plate"
//
// The model runs on this computer; nothing is sent anywhere.
import { ensureModel } from "homeplate";

const prompt = process.argv.slice(2).join(" ") || "Say hello in five words.";
const ep = await ensureModel({ task: "chat", start: true });

if (!ep.ok) {
  console.log(`No local model (${ep.reason}). This is where your app would use its usual service.`);
  process.exit(1);
}

try {
  console.error(`Using ${ep.model} at ${ep.baseUrl}`);
  const r = await fetch(`${ep.baseUrl}/chat/completions`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    // Leave room: a model that thinks before answering spends part of max_tokens on that.
    body: JSON.stringify({ model: ep.model, messages: [{ role: "user", content: prompt }], max_tokens: 1024 }),
  });
  const choice = (await r.json()).choices[0];
  const text = (choice.message.content || "").trim();
  console.log(text || (choice.finish_reason === "length"
    ? "(the model used its whole reply length thinking; ask again with a larger max_tokens)"
    : "(the model returned an empty reply)"));
} finally {
  await ep.stop();
}
