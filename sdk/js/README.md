# homeplate (JavaScript)

Ask Home Plate which local AI model runs best on this machine for a task, and get an
OpenAI-compatible endpoint for it. This package calls the `homeplate` command line, so install
Home Plate first: https://homeplate-app.pages.dev/install

It is not published on npm. Install it from the release file:

```
npm install https://homeplate-app.pages.dev/download/homeplate-js.tgz
```

```js
import { pickModel, ensureModel } from "homeplate";

const quick = await pickModel({ task: "chat", mode: "logic" });  // estimates only, about a second
console.log(quick.winner?.name);

const ep = await ensureModel({ task: "agent", start: true });
if (ep.ok) {
  const r = await fetch(`${ep.baseUrl}/chat/completions`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ model: ep.model, messages: [{ role: "user", content: "Hello" }] }),
  });
  console.log((await r.json()).choices[0].message.content);
  await ep.stop();
} else {
  console.log("no local model, falling back:", ep.reason);
}
```

`ensureModel` never throws for "nothing suitable" or "Home Plate not installed". It returns
`{ ok: false, reason }` so your app can fall back to whatever it uses otherwise. It does throw a
`TypeError` for invalid arguments, before anything runs: the task must be a lower-case task name
such as `chat` or `speech-to-text`, and numbers must be in range.

The SDK never uses a shell. It starts `homeplate` directly with an argument list.

Set `HOMEPLATE_BIN` to use a specific `homeplate` executable, or `HOMEPLATE_PYTHON` to a Python
that has Home Plate installed. On Windows, `.cmd` and `.bat` files are refused, because Windows
runs them through cmd.exe, which reads the arguments again. Point it at `homeplate.exe` instead.

Nothing about the machine is sent anywhere. MIT licensed.
