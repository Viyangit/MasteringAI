import json

from fastapi.testclient import TestClient

from app.main import app
from app.metrics import RequestMetrics, summarise
from app.tokens import ContextBudget, estimate_tokens

client = TestClient(app)


def test_tamil_costs_more_tokens_than_english():
    english = "I want to learn machine learning"
    tamil = "நான் இயந்திரக் கற்றலைக் கற்றுக்கொள்ள விரும்புகிறேன்"
    assert estimate_tokens(tamil) > estimate_tokens(english) * 2


def test_budget_compacts_long_history():
    budget = ContextBudget(window=2_000, system=200, retrieved=200, max_output=200)
    history = [{"role": "user", "content": "word " * 200} for _ in range(20)]
    fitted, compacted = budget.fit_history(history)
    assert compacted is True
    assert "compacted" in fitted[0]["content"]
    assert len(fitted) < len(history)


def test_budget_leaves_short_history_alone():
    budget = ContextBudget()
    history = [{"role": "user", "content": "hello"}]
    fitted, compacted = budget.fit_history(history)
    assert compacted is False and fitted == history


def test_stream_emits_meta_tokens_done_with_metrics():
    with client.stream("POST", "/chat/stream",
                       json={"message": "Explain gravity simply"}) as resp:
        assert resp.status_code == 200
        body = "".join(resp.iter_text())
    assert "event: meta" in body
    assert "event: token" in body
    assert "event: done" in body
    done = json.loads(body.rsplit("data: ", 1)[1])
    assert done["finish_reason"] == "stop"
    assert done["output_tokens"] > 0
    assert done["ttft_ms"] is not None and done["ttft_ms"] < done["total_ms"]


def test_max_output_truncation_is_detected():
    with client.stream("POST", "/chat/stream",
                       json={"message": "hi", "max_output_tokens": 3}) as resp:
        body = "".join(resp.iter_text())
    done = json.loads(body.rsplit("data: ", 1)[1])
    assert done["finish_reason"] == "length"


def test_metrics_summary_percentiles(tmp_path):
    log = tmp_path / "requests.jsonl"
    for i in range(20):
        m = RequestMetrics(request_id=str(i), model="m", provider="mock",
                           input_tokens=100, output_tokens=50)
        m.ttft_ms = 100 + i * 10
        m.total_ms = 1000 + i * 100
        m.log(log)
    summary = summarise(log)
    assert summary["requests"] == 20
    assert summary["ttft_ms"]["p50"] < summary["ttft_ms"]["p95"]
    assert summary["input_tokens_total"] == 2000
