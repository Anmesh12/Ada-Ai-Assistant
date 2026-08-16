"""Runnable local Ada runtime.

The runtime uses an OpenAI-compatible chat endpoint when configured. This keeps
Ada's application layer independent from a particular model provider.
"""
from __future__ import annotations

import json
import os
import urllib.request
from typing import Any

SYSTEM_PROMPT = (
    "You are Ada, a sweet, playful, friendly voice-first AI assistant. "
    "Prefer concise natural spoken answers. Use Hindi-English (Hinglish) when "
    "the user does. Never claim to have generated media unless a media tool "
    "actually returned it."
)


def generate(messages: list[dict[str, str]]) -> str:
    """Generate one response through an OpenAI-compatible endpoint."""
    base_url = os.getenv("ADA_LLM_BASE_URL", "http://localhost:11434/v1").rstrip("/")
    model = os.getenv("ADA_LLM_MODEL", "llama3.2:3b")
    api_key = os.getenv("ADA_LLM_API_KEY", "local")
    payload = json.dumps({"model": model, "messages": messages, "stream": False}).encode()
    request = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        data: dict[str, Any] = json.loads(response.read().decode())
    return data["choices"][0]["message"]["content"].strip()


class AdaRuntime:
    def __init__(self) -> None:
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    def chat(self, text: str) -> str:
        self.messages.append({"role": "user", "content": text})
        answer = generate(self.messages)
        self.messages.append({"role": "assistant", "content": answer})
        return answer

    def reset(self) -> None:
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]


if __name__ == "__main__":
    ada = AdaRuntime()
    print("Ada is ready. Type 'exit' to stop.")
    while True:
        try:
            text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() in {"exit", "quit"}:
            break
        try:
            print("Ada:", ada.chat(text))
        except Exception as exc:
            print(f"Ada backend error: {exc}")
