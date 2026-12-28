# Learning Companion Agent

A learning-companion agent for students in India: answers questions from a
document set, remembers the user across sessions, calls tools, refuses unsafe
or off-topic requests, and ships with an eval suite and traces. Built as one
flagship project across a 7-day sprint; each day adds a layer with measured
proof, not just features.

## Day 1 — Streaming core with token/TTFT logging (done)

FastAPI + Server-Sent Events chat where every request logs input/output
tokens, time-to-first-token (TTFT), total latency and inter-token latency,
because perceived latency is TTFT, not total time — and cost is per token.

- `POST /chat/stream` — SSE stream: `meta` event (request id, estimated
  input tokens, whether history was compacted), `token` events as generated,
  `done` event with finish reason and measured metrics.
- `GET /metrics` — p50/p95 TTFT, total and inter-token latency from the
  append-only JSONL request log (`logs/requests.jsonl`).
- Context budget guard: system / retrieved / history / output token
  allowances; history compacts before the window fills.
- Client disconnects cancel generation — no paying for tokens nobody reads.
- Truncation (`finish_reason: length`) is detected and reported distinctly
  from normal completion.
- Mock provider by default (runs and tests offline, no key). Set
  `LLM_API_KEY` (optional `LLM_BASE_URL`, `LLM_MODEL`) for any
  OpenAI-compatible endpoint; provider usage counts then replace estimates.

Token estimation note: the estimator is script-aware (Tamil/Hindi text
fragments into far more tokens on English-centric tokenizers, so the same
meaning costs several times more) and labelled an estimate in every log
record; provider usage is the billing truth when available.

### Run

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app.main:app --reload
curl -N -X POST localhost:8000/chat/stream \
  -H 'content-type: application/json' \
  -d '{"message": "Explain photosynthesis simply"}'
curl localhost:8000/metrics
.venv/bin/python -m pytest -q   # 6 tests
```

## Roadmap

- Day 2: LangGraph workflow, persistent memory, one MCP server.
- Day 3: RAG with pgvector, hybrid retrieval, measured recall@5.
- Day 4: Guardrails — injection defence, PII, refusal behaviour, attack set.
- Day 5: Evals — 30-case golden dataset, cost/latency beside quality.
- Day 6: Tracing, Docker, CI running evals on each push.
- Day 7: Demo, five-user test, failure-mode write-up.
