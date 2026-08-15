from pathlib import Path

from rag.generator import REFUSAL_ANSWER, extract_citations
from rag.ingest import ingest_all
from rag.store import DocumentStore
from tests.conftest import FakeEmbedder, make_config, make_pipeline


def _pipeline(tmp_path: Path, docs_dir: Path, **cfg_overrides):
    cfg = make_config(tmp_path, **cfg_overrides)
    store = DocumentStore(cfg.chroma_dir)
    ingest_all(cfg, embedder=FakeEmbedder(), store=store)
    return make_pipeline(cfg)


def test_grounded_answer_has_citations(tmp_path: Path, docs_dir: Path):
    pipeline = _pipeline(tmp_path, docs_dir, refusal_similarity_threshold=0.0)
    result = pipeline.ask("What does onboarding include according to the handbook?")
    assert not result.refusal
    assert "[1]" in result.answer
    assert result.sources
    assert result.sources[0]["source_file"] == "handbook.md"
    assert result.sources[0]["n"] == 1
    assert result.sources[0]["snippet"]
    assert result.latency_ms >= 0
    assert result.contexts


def test_refusal_when_similarity_below_threshold(tmp_path: Path, docs_dir: Path):
    pipeline = _pipeline(tmp_path, docs_dir, refusal_similarity_threshold=0.99)
    result = pipeline.ask("completely unrelated quantum entanglement poetry question xyzzy")
    assert result.refusal
    assert result.answer == REFUSAL_ANSWER
    assert result.sources == []


def test_refusal_skips_llm_call(tmp_path: Path, docs_dir: Path):
    from rag.llm import StubProvider

    cfg = make_config(tmp_path, refusal_similarity_threshold=0.99)
    store = DocumentStore(cfg.chroma_dir)
    ingest_all(cfg, embedder=FakeEmbedder(), store=store)
    stub = StubProvider()
    from rag.pipeline import Pipeline

    pipeline = Pipeline(cfg, embedder=FakeEmbedder(), store=store, provider=stub)
    pipeline.ask("unrelated gibberish question qwertyuiop")
    assert stub.calls == []


def test_llm_refusal_string_honored(tmp_path: Path, docs_dir: Path):
    cfg = make_config(tmp_path, refusal_similarity_threshold=0.0)
    store = DocumentStore(cfg.chroma_dir)
    ingest_all(cfg, embedder=FakeEmbedder(), store=store)

    from rag.llm import LLMProvider  # noqa: F401

    class RefusingStub:
        def complete(self, system: str, user: str) -> str:
            return "I don't have a source for that."

    from rag.pipeline import Pipeline

    pipeline = Pipeline(cfg, embedder=FakeEmbedder(), store=store, provider=RefusingStub())
    result = pipeline.ask("what is onboarding")
    assert result.refusal
    assert result.answer == REFUSAL_ANSWER


def test_extract_citations():
    assert extract_citations("claim one [1] and [3], also [2][1]") == [1, 3, 2, 1]
    assert extract_citations("no citations here") == []


def test_stream_yields_tokens_and_done(tmp_path: Path, docs_dir: Path):
    pipeline = _pipeline(tmp_path, docs_dir, refusal_similarity_threshold=0.0)
    kinds = [kind for kind, _ in pipeline.stream("What does onboarding include?")]
    assert "meta" in kinds
    assert "token" in kinds
    assert "done" in kinds


def test_stream_refuses_when_ungrounded(tmp_path: Path, docs_dir: Path):
    pipeline = _pipeline(tmp_path, docs_dir, refusal_similarity_threshold=0.99)
    events = list(pipeline.stream("completely unrelated quantum question xyzzy"))
    meta = next(p for k, p in events if k == "meta")
    assert meta["refusal"] is True
    tokens = "".join(p for k, p in events if k == "token")
    assert tokens == REFUSAL_ANSWER


def test_stream_done_result_has_sources(tmp_path: Path, docs_dir: Path):
    pipeline = _pipeline(tmp_path, docs_dir, refusal_similarity_threshold=0.0)
    events = list(pipeline.stream("What does onboarding include according to the handbook?"))
    done = next(p for k, p in events if k == "done")
    assert done.sources
    assert done.sources[0]["source_file"] == "handbook.md"
