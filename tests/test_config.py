from pathlib import Path

import pytest

from rag.config import AppConfig, PreflightState, load_config, preflight
from rag.loaders import is_supported
from tests.conftest import write_doc


def test_load_config_defaults(tmp_path: Path):
    cfg = load_config(tmp_path)
    assert cfg.root == tmp_path
    assert cfg.top_k == 5
    assert cfg.chunk_overlap_chars == 64 * 4
    assert cfg.api_host == "127.0.0.1"
    assert cfg.judge_provider == "auto"
    assert cfg.evals_corpus == "generic"
    assert cfg.provider == "gemini"


def test_load_config_reads_yaml(tmp_path: Path):
    (tmp_path / "config.yaml").write_text(
        "rag:\n  top_k: 9\nllm:\n  provider: openai\n", encoding="utf-8"
    )
    cfg = load_config(tmp_path)
    assert cfg.top_k == 9
    assert cfg.provider == "openai"


def test_load_config_reads_evals_yaml(tmp_path: Path):
    (tmp_path / "config.yaml").write_text(
        "evals:\n  judge_provider: openai\n  corpus: handbook\n", encoding="utf-8"
    )
    cfg = load_config(tmp_path)
    assert cfg.judge_provider == "openai"
    assert cfg.evals_corpus == "handbook"


def test_env_override_beats_yaml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    (tmp_path / "config.yaml").write_text("rag:\n  top_k: 9\n", encoding="utf-8")
    monkeypatch.setenv("RAG_TOP_K", "3")
    cfg = load_config(tmp_path)
    assert cfg.top_k == 3


def test_env_model_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("RAG_LLM_MODEL", "custom-model")
    cfg = load_config(tmp_path)
    assert cfg.gemini_model == "custom-model"


def test_invalid_overlap_rejected(tmp_path: Path):
    with pytest.raises(ValueError, match="overlap"):
        AppConfig(root=tmp_path, chunk_target_tokens=64, chunk_overlap_tokens=64)


def test_invalid_provider_rejected(tmp_path: Path):
    with pytest.raises(ValueError, match="provider"):
        AppConfig(root=tmp_path, provider="notreal")


def test_invalid_judge_rejected(tmp_path: Path):
    with pytest.raises(ValueError, match="judge"):
        AppConfig(root=tmp_path, judge_provider="notreal")


def test_ollama_provider_allowed(tmp_path: Path):
    cfg = AppConfig(root=tmp_path, provider="ollama")
    assert cfg.provider == "ollama"
    assert not preflight(cfg)[0] == PreflightState.MISSING_KEY


def test_preflight_no_documents(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GEMINI_API_KEY", "x" * 20)
    cfg = load_config(tmp_path)
    state, message = preflight(cfg)
    assert state == PreflightState.NO_DOCUMENTS
    assert "documents/" in message


def test_preflight_missing_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("RAG_LLM_PROVIDER", raising=False)
    write_doc(tmp_path / "documents", "a.md", "# A\nhello")
    cfg = load_config(tmp_path)
    state, message = preflight(cfg)
    assert state == PreflightState.MISSING_KEY
    assert "setup" in message


def test_preflight_ok_stub(tmp_path: Path, docs_dir, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("RAG_LLM_PROVIDER", "stub")
    cfg = load_config(tmp_path)
    state, _ = preflight(cfg)
    assert state == PreflightState.OK


def test_howto_file_is_not_a_document(tmp_path: Path):
    write_doc(tmp_path / "documents", "HOW_TO_ADD_DOCUMENTS.txt", "instructions")
    cfg = load_config(tmp_path)
    state, _ = preflight(cfg)
    assert state == PreflightState.NO_DOCUMENTS


def test_is_supported():
    assert is_supported(Path("a.md"))
    assert is_supported(Path("a.txt"))
    assert is_supported(Path("a.PDF"))
    assert not is_supported(Path("a.exe"))
