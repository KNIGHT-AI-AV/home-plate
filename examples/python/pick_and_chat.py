"""Example: an app that uses the best local model for chat if this machine has one, and falls back if not.

    (install Home Plate first: https://homeplate-app.pages.dev/install)
    python pick_and_chat.py "Write a haiku about home plate"

Standard library only. The model runs on this computer; nothing is sent anywhere.
"""
import json
import sys
import urllib.request

import homeplate


def chat(base_url: str, model: str, prompt: str) -> str:
    # Leave room: a model that thinks before answering spends part of max_tokens on that.
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 1024}).encode()
    req = urllib.request.Request(f"{base_url}/chat/completions", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        choice = json.loads(r.read())["choices"][0]
    text = (choice["message"].get("content") or "").strip()
    if not text and choice.get("finish_reason") == "length":
        return "(the model used its whole reply length thinking; ask again with a larger max_tokens)"
    return text


def main() -> int:
    prompt = " ".join(sys.argv[1:]) or "Say hello in five words."
    # Pick the best installed chat model (a short real check), and start its server if it needs one.
    with homeplate.ensure_model("chat", start=True) as ep:
        if not ep.ok:
            print(f"No local model ({ep.reason}). This is where your app would use its usual service.")
            return 1
        print(f"Using {ep.model} at {ep.base_url}", file=sys.stderr)
        print(chat(ep.base_url, ep.model, prompt))
    return 0


if __name__ == "__main__":
    sys.exit(main())
