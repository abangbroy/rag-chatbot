from fastapi.testclient import TestClient

from api.main import create_app
from rag.generator import AskResult
from rag.llm import RateLimitedError


class OkPipeline:
    def health(self):
        return {
            "status": "ok",
            "reason": None,
            "indexed_documents": 2,
            "indexed_chunks": 40,
            "embedder": "all-MiniLM-L6-v2",
            "llm_provider": "stub",
        }

    def ask(self, question: str) -> AskResult:
        if "boom" in question:
            raise RuntimeError("kaboom")
        if "slow down" in question:
            raise RateLimitedError("quota")
        return AskResult(
            question=question,
            answer="Answer with a citation [1].",
            refusal=False,
            sources=[
                {
                    "n": 1,
                    "title": "T",
                    "source_file": "a.md",
                    "section": "S",
                    "snippet": "x",
                    "chunk_id": "a.md::0",
                }
            ],
            latency_ms=5,
        )

    def stream(self, question: str):
        if "boom" in question:
            raise RuntimeError("kaboom")
        if "slow down" in question:
            raise RateLimitedError("quota")
        yield ("meta", {"refusal": False, "sources": [], "retrieval_ms": 1})
        yield ("token", "Hello ")
        yield ("token", "world")
        yield (
            "done",
            AskResult(
                question=question,
                answer="Hello world [1].",
                refusal=False,
                sources=[
                    {
                        "n": 1,
                        "title": "T",
                        "source_file": "a.md",
                        "section": "S",
                        "snippet": "x",
                        "chunk_id": "a.md::0",
                    }
                ],
                latency_ms=5,
            ),
        )


class DegradedPipeline:
    def health(self):
        return {
            "status": "degraded",
            "reason": "index_empty",
            "indexed_documents": 0,
            "indexed_chunks": 0,
        }


def _client(pipeline) -> TestClient:
    return TestClient(create_app(pipeline=pipeline))


def test_ask_ok():
    res = _client(OkPipeline()).post("/ask", json={"question": "what is onboarding"})
    assert res.status_code == 200
    body = res.json()
    assert body["answer"].startswith("Answer")
    assert body["refusal"] is False
    assert body["sources"][0]["n"] == 1
    assert body["latency_ms"] >= 0


def test_ask_validation_errors():
    client = _client(OkPipeline())
    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert client.post("/ask", json={"question": "x" * 2001}).status_code == 422
    assert client.post("/ask", json={}).status_code == 422


def test_ask_503_when_no_pipeline():
    client = _client(None)
    res = client.post("/ask", json={"question": "hi"})
    assert res.status_code == 503
    assert "No documents indexed" in res.json()["detail"]


def test_ask_503_when_degraded():
    res = _client(DegradedPipeline()).post("/ask", json={"question": "hi"})
    assert res.status_code == 503


def test_ask_429_on_rate_limit():
    res = _client(OkPipeline()).post("/ask", json={"question": "please slow down now"})
    assert res.status_code == 429
    assert "rate-limited" in res.json()["detail"]


def test_ask_500_has_request_id():
    res = _client(OkPipeline()).post("/ask", json={"question": "make it boom"})
    assert res.status_code == 500
    detail = res.json()["detail"]
    assert detail["error"] == "internal_error"
    assert len(detail["request_id"]) == 12


def test_health_ok():
    res = _client(OkPipeline()).get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["indexed_chunks"] == 40


def test_health_degraded():
    res = _client(DegradedPipeline()).get("/health")
    assert res.status_code == 503
    assert res.json()["reason"] == "index_empty"


def test_openapi_docs_available():
    assert "/docs" in [r.path for r in _client(OkPipeline()).app.routes]


def test_ask_stream_yields_events():
    client = _client(OkPipeline())
    with client.stream("POST", "/ask/stream", json={"question": "hi"}) as resp:
        assert resp.status_code == 200
        body = resp.read().decode()
    assert "event: meta" in body
    assert "event: token" in body
    assert '"Hello "' in body
    assert "event: done" in body
    assert "Hello world" in body


def test_ask_stream_500_has_error_event():
    client = _client(OkPipeline())
    with client.stream("POST", "/ask/stream", json={"question": "make it boom"}) as resp:
        body = resp.read().decode()
    assert "event: error" in body
    assert "internal_error" in body


def test_ask_stream_429_has_rate_limited_event():
    client = _client(OkPipeline())
    with client.stream("POST", "/ask/stream", json={"question": "please slow down now"}) as resp:
        body = resp.read().decode()
    assert "event: error" in body
    assert "rate_limited" in body


def test_ask_stream_503_when_no_pipeline():
    client = _client(None)
    res = client.post("/ask/stream", json={"question": "hi"})
    assert res.status_code == 503
