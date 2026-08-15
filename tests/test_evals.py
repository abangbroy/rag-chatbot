import json
from pathlib import Path

from evals.metrics import citation_coverage
from evals.run_evals import load_golden, run
from rag.config import load_config
from tests.conftest import FakeEmbedder, make_config


def test_citation_coverage_math():
    assert citation_coverage("a [1] b [2]", 3) == 1.0
    assert citation_coverage("a [1] b [9]", 3) == 0.5
    assert citation_coverage("no markers", 3) == 1.0


def test_golden_set_shape():
    records = load_golden()
    assert 8 <= len(records) <= 20
    ids = [r["id"] for r in records]
    assert len(ids) == len(set(ids))
    assert any(r.get("expect_refusal") for r in records)
    assert any(not r.get("expect_refusal") for r in records)
    # reference answers should be real, not placeholders
    for rec in records:
        if not rec.get("expect_refusal"):
            assert len(rec.get("reference_answer", "")) > 20
            assert "summary of" not in rec["reference_answer"].lower()


def test_run_evals_end_to_end_stub(tmp_path: Path, docs_dir: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RAG_LLM_PROVIDER", "stub")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    make_config(tmp_path)
    out = tmp_path / "results.json"
    from rag.llm import StubProvider

    exit_code = run(
        root=tmp_path,
        out_path=out,
        embedder=FakeEmbedder(),
        provider=StubProvider(),
        cache_p=tmp_path / "cache.jsonl",
    )
    assert exit_code == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["llm_provider"] == "stub"
    assert data["metrics"]["refusal_accuracy"] is not None
    assert 0.0 <= data["metrics"]["refusal_accuracy"] <= 1.0
    assert len(data["per_question"]) == len(load_golden())


def test_evals_gate_fails_below_threshold(tmp_path: Path, docs_dir: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RAG_LLM_PROVIDER", "stub")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("RAG_EVALS_MIN_FAITHFULNESS", "0.99")  # impossible to pass with stub
    make_config(tmp_path)
    out = tmp_path / "results.json"

    class ScoringStub:
        """Stub that answers questions AND responds to judge prompts with SCORE."""

        def complete(self, system: str, user: str) -> str:
            if "strict evaluator" in system or "evaluation judge" in system:
                return "SCORE: 0.1"
            return "Based on the indexed documents [1]: summary."

        def stream(self, system: str, user: str) -> object:
            yield self.complete(system, user)

    exit_code = run(
        root=tmp_path,
        out_path=out,
        embedder=FakeEmbedder(),
        provider=ScoringStub(),
        cache_p=tmp_path / "cache.jsonl",
    )
    assert exit_code == 2  # gate failed


def test_corpus_override(tmp_path: Path, docs_dir: Path, monkeypatch):
    from evals import run_evals

    custom = tmp_path / "golden_custom.jsonl"
    custom.write_text(
        json.dumps(
            {
                "id": "custom_q",
                "question": "What is onboarding?",
                "reference_answer": "First week: laptop setup, accounts, team meeting.",
                "expect_refusal": False,
            }
        ),
        encoding="utf-8",
    )
    # Patch the module-level path so golden_path_for resolves the custom set.
    monkeypatch.setattr(run_evals, "GOLDEN_PATH", custom)
    cfg = load_config(tmp_path)
    assert run_evals.golden_path_for(cfg) == custom
