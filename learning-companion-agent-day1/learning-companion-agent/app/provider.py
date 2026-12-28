"""Streaming LLM provider abstraction.

Default: a mock provider that streams a canned tutor reply token by token,
so the whole SSE + metrics pipeline runs and tests offline with no API key.
Set LLM_API_KEY (+ optional LLM_BASE_URL, LLM_MODEL) to stream from any
OpenAI-compatible chat completions endpoint; provider usage counts then
replace estimates in the metrics log.
"""
from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator
from dataclasses import dataclass

import httpx

from .tokens import estimate_tokens


@dataclass
class StreamChunk:
    text: str
    finish_reason: str | None = None
    usage: dict | None = None  # {"input_tokens": int, "output_tokens": int}


class MockProvider:
    name = "mock"
    model = "mock-tutor-1"

    async def stream(self, messages: list[dict], max_output: int,
                     temperature: float) -> AsyncIterator[StreamChunk]:
        last_user = next((m["content"] for m in reversed(messages)
                          if m["role"] == "user"), "")
        reply = (
            f"Good question. You asked: \"{last_user[:80]}\". "
            "Here is the short version first, then we will practise it together "
            "step by step until it sticks."
        )
        words = reply.split(" ")
        emitted = 0
        for i, word in enumerate(words):
            piece = word if i == 0 else " " + word
            emitted += estimate_tokens(piece)
            if emitted > max_output:
                yield StreamChunk(text="", finish_reason="length")
                return
            await asyncio.sleep(0.02)  # simulate inter-token latency
            yield StreamChunk(text=piece)
        yield StreamChunk(text="", finish_reason="stop")


class OpenAICompatibleProvider:
    name = "openai-compatible"

    def __init__(self) -> None:
        self.api_key = os.environ["LLM_API_KEY"]
        self.base_url = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
        self.model = os.getenv("LLM_MODEL", "gpt-4o-mini")

    async def stream(self, messages: list[dict], max_output: int,
                     temperature: float) -> AsyncIterator[StreamChunk]:
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_output,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}
        async with httpx.AsyncClient(timeout=120) as client:
            async with client.stream("POST", f"{self.base_url}/chat/completions",
                                     json=payload, headers=headers) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    import json
                    event = json.loads(data)
                    usage = event.get("usage")
                    choices = event.get("choices") or [{}]
                    delta = choices[0].get("delta", {}).get("content") or ""
                    yield StreamChunk(
                        text=delta,
                        finish_reason=choices[0].get("finish_reason"),
                        usage=({"input_tokens": usage["prompt_tokens"],
                                "output_tokens": usage["completion_tokens"]}
                               if usage else None),
                    )


def get_provider():
    if os.getenv("LLM_API_KEY"):
        return OpenAICompatibleProvider()
    return MockProvider()
