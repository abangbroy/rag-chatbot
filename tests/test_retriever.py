from pathlib import Path

from rag.ingest import ingest_all
from rag.retriever import Retriever
from rag.store import DocumentStore
from tests.conftest import FakeEmbedder, make_config


def _store_with_docs(tmp_path: Path, docs_dir: Path) -> DocumentStore:
    cfg = make_config(tmp_path)
    store = DocumentStore(cfg.chroma_dir)
    ingest_all(cfg, embedder=FakeEmbedder(), store=store)
    return store


def test_retrieve_returns_relevant_source(tmp_path: Path, docs_dir: Path):
    store = _store_with_docs(tmp_path, docs_dir)
    retriever = Retriever(store, FakeEmbedder())
    results = retriever.retrieve("onboarding checklist manager", top_k=3)
    assert results
    assert results[0].source_file == "handbook.md"
    assert results[0].similarity > 0.0
    assert "handbook.md::" in results[0].chunk_id
    assert results[0].section


def test_top_k_respected(tmp_path: Path, docs_dir: Path):
    store = _store_with_docs(tmp_path, docs_dir)
    retriever = Retriever(store, FakeEmbedder())
    assert len(retriever.retrieve("leave policy portal", top_k=2)) <= 2


def test_empty_store_returns_nothing(tmp_path: Path):
    cfg = make_config(tmp_path)
    store = DocumentStore(cfg.chroma_dir)
    retriever = Retriever(store, FakeEmbedder())
    assert retriever.retrieve("anything", top_k=3) == []
