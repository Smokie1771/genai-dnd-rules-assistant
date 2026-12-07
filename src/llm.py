"""Minimal client for Ollama's /api/chat. Records tokens and latency of every call."""
import time
import requests

from . import config


class Usage:
    """Accumulates the cost of one request (several LLM calls for the agent)."""

    def __init__(self):
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.seconds = 0.0

    def add(self, resp_json, seconds):
        self.calls += 1
        self.prompt_tokens += resp_json.get("prompt_eval_count", 0) or 0
        self.completion_tokens += resp_json.get("eval_count", 0) or 0
        self.seconds += seconds

    def as_dict(self):
        return {
            "llm_calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "latency_s": round(self.seconds, 3),
        }


def chat(messages, seed, usage=None, tools=None, temperature=None):
    """One call to the model. Returns the assistant message (dict)."""
    body = {
        "model": config.LLM_MODEL,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": config.TEMPERATURE if temperature is None else temperature,
            "seed": seed,
            "num_ctx": config.NUM_CTX,
            "num_predict": config.MAX_TOKENS,
        },
    }
    if tools:
        body["tools"] = tools
    t0 = time.perf_counter()
    r = requests.post(f"{config.OLLAMA_URL}/api/chat", json=body, timeout=600)
    r.raise_for_status()
    data = r.json()
    if usage is not None:
        usage.add(data, time.perf_counter() - t0)
    return data["message"]
