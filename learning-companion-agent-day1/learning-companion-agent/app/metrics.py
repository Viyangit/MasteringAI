"""Per-request token/latency logging (Roadmap v2 cluster 1.1 build proof).

Every chat request appends one JSON line to logs/requests.jsonl with:
input/output token counts, time-to-first-token (TTFT), total latency,
inter-token latency, model, and finish reason. /metrics summarises
p50/p95 so interview answers come from measured data, not vibes.
"""
from __future__ import annotations

import json
import statistics
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

LOG_PATH = Path(__file__).resolve().parent.parent / "logs" / "requests.jsonl"


@dataclass
class RequestMetrics:
    request_id: str
    model: str
    provider: str
    input_tokens: int
    output_tokens: int = 0
    ttft_ms: float | None = None
    total_ms: float | None = None
    finish_reason: str = "stop"
    token_source: str = "estimate"  # "provider" when usage comes from the API
    _started: float = field(default_factory=time.perf_counter, repr=False)
    _first_token_at: float | None = field(default=None, repr=False)

    def mark_first_token(self) -> None:
        if self._first_token_at is None:
            self._first_token_at = time.perf_counter()
            self.ttft_ms = (self._first_token_at - self._started) * 1000

    def finish(self, finish_reason: str = "stop") -> None:
        self.finish_reason = finish_reason
        self.total_ms = (time.perf_counter() - self._started) * 1000

    @property
    def inter_token_ms(self) -> float | None:
        """Average gap between output tokens after the first."""
        if self.ttft_ms is None or self.total_ms is None or self.output_tokens < 2:
            return None
        return (self.total_ms - self.ttft_ms) / (self.output_tokens - 1)

    def to_record(self) -> dict:
        rec = asdict(self)
        rec.pop("_started"), rec.pop("_first_token_at")
        rec["inter_token_ms"] = self.inter_token_ms
        rec["ts"] = time.time()
        return rec

    def log(self, path: Path = LOG_PATH) -> dict:
        rec = self.to_record()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        return rec


def _pct(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[int(pct) - 1]


def summarise(path: Path = LOG_PATH) -> dict:
    if not path.exists():
        return {"requests": 0}
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        return {"requests": 0}

    def stats(key: str) -> dict:
        vals = [r[key] for r in rows if r.get(key) is not None]
        return {"p50": _pct(vals, 50), "p95": _pct(vals, 95), "n": len(vals)}

    return {
        "requests": len(rows),
        "input_tokens_total": sum(r["input_tokens"] for r in rows),
        "output_tokens_total": sum(r["output_tokens"] for r in rows),
        "ttft_ms": stats("ttft_ms"),
        "total_ms": stats("total_ms"),
        "inter_token_ms": stats("inter_token_ms"),
        "finish_reasons": {fr: sum(1 for r in rows if r["finish_reason"] == fr)
                           for fr in {r["finish_reason"] for r in rows}},
    }
