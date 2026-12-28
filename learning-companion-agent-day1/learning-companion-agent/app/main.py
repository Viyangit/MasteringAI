"""Learning-companion agent — Day 1 core.

FastAPI + SSE streaming chat with per-request token/TTFT logging and a
context-budget guard. Run: uvicorn app.main:app --reload
Then: curl -N -X POST localhost:8000/chat/stream \
        -H 'content-type: application/json' \
        -d '{"message": "Explain photosynthesis simply"}'
"""
from __future__ import annotations

import asyncio
import json
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .metrics import RequestMetrics, summarise
from .provider import get_provider
from .tokens import ContextBudget, estimate_messages, estimate_tokens

app = FastAPI(title="Learning Companion Agent")
provider = get_provider()
budget = ContextBudget()

SYSTEM_PROMPT = (
    "You are a patient learning companion for students in India. "
    "Explain simply first, then add depth. Keep answers concise. "
    "Reply in the language the student uses."
)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    history: list[dict] = Field(default_factory=list)
    temperature: float = Field(default=0.7, ge=0, le=2)
    max_output_tokens: int = Field(default=512, ge=1, le=4096)


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@app.get("/health")
async def health() -> dict:
    return {"ok": True, "provider": provider.name, "model": provider.model}


@app.get("/metrics")
async def metrics() -> dict:
    """p50/p95 TTFT, total and inter-token latency from the request log."""
    return summarise()


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest, request: Request) -> StreamingResponse:
    history, compacted = budget.fit_history(req.history)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        *history,
        {"role": "user", "content": req.message},
    ]
    metrics = RequestMetrics(
        request_id=uuid.uuid4().hex[:12],
        model=provider.model,
        provider=provider.name,
        input_tokens=estimate_messages(messages),
    )

    async def event_stream():
        yield sse("meta", {"request_id": metrics.request_id,
                           "input_tokens_est": metrics.input_tokens,
                           "history_compacted": compacted})
        finish_reason = "stop"
        try:
            async for chunk in provider.stream(messages, req.max_output_tokens,
                                               req.temperature):
                if await request.is_disconnected():
                    # Stop paying for tokens nobody reads (cluster 1.1).
                    finish_reason = "client_disconnected"
                    break
                if chunk.usage:
                    metrics.input_tokens = chunk.usage["input_tokens"]
                    metrics.output_tokens = chunk.usage["output_tokens"]
                    metrics.token_source = "provider"
                if chunk.text:
                    metrics.mark_first_token()
                    if metrics.token_source == "estimate":
                        metrics.output_tokens += estimate_tokens(chunk.text)
                    yield sse("token", {"text": chunk.text})
                if chunk.finish_reason:
                    finish_reason = chunk.finish_reason
        except asyncio.CancelledError:
            finish_reason = "client_disconnected"
            raise
        finally:
            metrics.finish(finish_reason)
            record = metrics.log()
        yield sse("done", {"finish_reason": finish_reason,
                           "input_tokens": record["input_tokens"],
                           "output_tokens": record["output_tokens"],
                           "ttft_ms": record["ttft_ms"],
                           "total_ms": record["total_ms"],
                           "token_source": record["token_source"]})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache",
                 "X-Accel-Buffering": "no"},  # stop proxies buffering SSE
    )
