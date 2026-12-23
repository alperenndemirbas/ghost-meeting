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
# How many of gemma4's 43 layers run on the 4 GB GPU; the rest use the CPU and RAM.
# Ollama chooses 42 by itself, which fills the memory to the brim: as soon as
# Whisper needed some, the whole GPU stalled (YOLO froze for 15 s, the LLM for 40 s).
# With 36, about 330 MB stay free: 15 of 15 rounds fine, answers ~0.3 s slower.
GPU_LAYERS = 36
# How long to wait for an answer; a question normally takes ~2-3 s.
CHAT_TIMEOUT = 120
# Loading usually takes ~20 s, but the first load after a reboot (files not yet in
# the disk cache) took over 2 min. Giving up makes Ollama cancel the load, so wait.
WARM_UP_TIMEOUT = 600


@dataclass(frozen=True)
class LlmReply:
    text: str  # exactly what the model wrote
    data: dict | None  # the text read as a JSON object; None if it was not one
    # Where the time went, as Ollama measured it (seconds and token counts); None if unknown.
    timings: dict | None = None


class LlmClient(Protocol):
    def chat(self, messages: list[dict], schema: dict) -> LlmReply: ...


def _post_json(url: str, body: dict, timeout: float) -> dict:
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
        post: Callable[[str, dict, float], dict] = _post_json,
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
                "options": {
                    "temperature": 0,  # always pick the most likely answer
                    "num_gpu": GPU_LAYERS,
                },
            },
            CHAT_TIMEOUT,
        )
        text = answer.get("message", {}).get("content", "")
        return LlmReply(text, _json_object(text), _timings(answer))

    def warm_up(self) -> None:
        """Load the model into memory without asking anything (empty conversation)."""
        self._post(
            self._url,
            {
                "model": self._model,
                "messages": [],
                "keep_alive": KEEP_ALIVE,
                "options": {"num_gpu": GPU_LAYERS},
            },
            WARM_UP_TIMEOUT,
        )


# Ollama's names (durations in nanoseconds) -> our names in the trace.
_TIMING_FIELDS = {
    "total_duration": "total",
    "load_duration": "load",  # large = the model had to be loaded again
    "prompt_eval_duration": "prompt",  # reading our prompt
    "prompt_eval_count": "prompt_tokens",
    "eval_duration": "generate",  # writing the answer
    "eval_count": "generated_tokens",
}


def _timings(answer: dict) -> dict | None:
    timings = {}
    for ollama_name, our_name in _TIMING_FIELDS.items():
        if ollama_name in answer:
            value = answer[ollama_name]
            timings[our_name] = round(value / 1e9, 2) if ollama_name.endswith("duration") else value
    return timings or None


def _json_object(text: str) -> dict | None:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None
