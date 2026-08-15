from pathlib import Path

from tests.conftest import FakeEmbedder, write_doc


def test_calibrate_returns_zero_when_docs_present(tmp_path: Path, docs_dir: Path, monkeypatch):
    from rag.calibrate import calibrate

    monkeypatch.setenv("RAG_LLM_PROVIDER", "stub")
    monkeypatch.setenv("RAG_TOP_K", "3")
    # calibrate loads config from root; point it at tmp_path which has docs.
    write_doc(tmp_path / "documents", "x.md", "# X\n\nsome content here for retrieval tests")
    exit_code = calibrate(tmp_path, embedder=FakeEmbedder())
    assert exit_code == 0


def test_calibrate_returns_one_when_no_docs(tmp_path: Path, monkeypatch):
    from rag.calibrate import calibrate

    monkeypatch.setenv("RAG_LLM_PROVIDER", "stub")
    exit_code = calibrate(tmp_path)
    assert exit_code == 1
