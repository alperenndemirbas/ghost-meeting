"""Talking to a local LLM through Ollama's HTTP API.

Ollama runs as a separate server (like MediaMTX does for video): we send the
conversation and a JSON schema to localhost:11434. With the schema in the
`format` field Ollama only lets the model write JSON that fits it (structured
output), so the answer is always a form we can read.
Only the standard library is used for HTTP, so there is no extra dependency.
"""

import json
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

DEFAULT_HOST = "http://localhost:11434"
# Keep the model loaded between questions; loading it takes ~20 s.
KEEP_ALIVE = "30m"


@dataclass(frozen=True)
class LlmReply:
    text: str  # exactly what the model wrote
    data: dict | None  # the text read as a JSON object; None if it was not one


class LlmClient(Protocol):
    def chat(self, messages: list[dict], schema: dict) -> LlmReply: ...


def _post_json(url: str, body: dict, timeout: float = 120) -> dict:
    request = urllib.request.Request(
        url, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


class OllamaClient:
    def __init__(
        self,
        model: str,
        host: str = DEFAULT_HOST,
        post: Callable[[str, dict], dict] = _post_json,
    ) -> None:
        """`post` does the HTTP call; tests pass a fake instead."""
        self._model = model
        self._url = f"{host}/api/chat"
        self._post = post

    def chat(self, messages: list[dict], schema: dict) -> LlmReply:
        answer = self._post(
            self._url,
            {
                "model": self._model,
                "messages": messages,
                "format": schema,  # the model can only write JSON that fits this
                "stream": False,  # one complete answer instead of word-by-word pieces
                "think": False,  # skip the model's hidden reasoning: slower, not needed
                "keep_alive": KEEP_ALIVE,
                "options": {"temperature": 0},  # always pick the most likely answer
            },
        )
        text = answer.get("message", {}).get("content", "")
        return LlmReply(text, _json_object(text))

    def warm_up(self) -> None:
        """Load the model into memory without asking anything (empty conversation)."""
        self._post(
            self._url, {"model": self._model, "messages": [], "keep_alive": KEEP_ALIVE}
        )


def _json_object(text: str) -> dict | None:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None
