from __future__ import annotations

import hashlib
import json
import logging
import os
from datetime import UTC, datetime
from pathlib import Path

from rag.config import PreflightState, load_config, preflight
from rag.llm import get_judge
from rag.pipeline import build_pipeline

EVALS_DIR = Path(__file__).resolve().parent
GOLDEN_PATH = EVALS_DIR / "golden_generic.jsonl"
RESULTS_PATH = EVALS_DIR / "results.json"
CACHE_PATH = EVALS_DIR / ".cache.jsonl"

# Default CI gate: fail the evals job when faithfulness or relevancy drops
# below these values. Override with RAG_EVALS_MIN_FAITHFULNESS / _RELEVANCY.
DEFAULT_MIN_FAITHFULNESS = 0.6
DEFAULT_MIN_RELEVANCY = 0.6

log = logging.getLogger(__name__)


class AnswerCache:
    def __init__(self, path: Path, namespace: str = "default") -> None:
        self.path = path
        self.namespace = namespace
        self._cache: dict[str, dict] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    rec = json.loads(line)
                    self._cache[rec["key"]] = rec["value"]
                except (json.JSONDecodeError, KeyError):
                    continue

    def key(self, question: str) -> str:
        return hashlib.sha256(f"{self.namespace}:{question}".encode()).hexdigest()[:16]

    def get_or_ask(self, question: str, ask_fn) -> dict:
        k = self.key(question)
        if k in self._cache:
            return self._cache[k]
        value = ask_fn(question)
        self._cache[k] = value
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"key": k, "value": value}) + "\n")
        return value


def load_golden(path: Path = GOLDEN_PATH) -> list[dict]:
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def golden_path_for(cfg) -> Path:
    """Corpus-specific golden set override (evals/corpus/<name>.jsonl), else generic."""
    if cfg.evals_corpus and cfg.evals_corpus != "generic":
        candidate = EVALS_DIR / "corpus" / f"{cfg.evals_corpus}.jsonl"
        if candidate.exists():
            return candidate
        log.warning(
            "evals.corpus=%s but %s missing; falling back to generic",
            cfg.evals_corpus,
            candidate,
        )
    return GOLDEN_PATH


def run(
    root: Path | None = None,
    out_path: Path | None = None,
    embedder=None,
    provider=None,
    cache_p: Path | None = None,
) -> int:
    from rag.config import setup_logging

    setup_logging(root or EVALS_DIR.parent)
    cfg = load_config(root)
    state, message = preflight(cfg)
    if state != PreflightState.OK:
        print(f"Cannot run evals: {message}")
        return 1

    if provider is None and cfg.provider == "stub":
        provider = _stub_provider()
    pipeline = build_pipeline(root, embedder=embedder, provider=provider)

    # Decoupled judge: don't let the generator grade its own answers.
    judge = get_judge(cfg) if provider is None else provider
    if judge is None:
        print(
            "No judge available. Set a provider with an API key (RAG_JUDGE_PROVIDER) "
            "or run with a real generator provider. Aborting."
        )
        return 1

    cache = AnswerCache(cache_p or cache_path(), namespace=f"gen:{cfg.provider}:{cfg.gemini_model}")

    def ask(question: str) -> dict:
        result = pipeline.ask(question)
        return {
            "answer": result.answer,
            "refusal": result.refusal,
            "sources": result.sources,
            "contexts": result.contexts,
        }

    records = load_golden(golden_path_for(cfg))
    rows = []
    for rec in records:
        got = cache.get_or_ask(rec["question"], ask)
        refusal_ok = bool(got["refusal"]) == bool(rec.get("expect_refusal", False))
        coverage = _coverage(got, rec)
        rows.append(
            {
                "id": rec["id"],
                "question": rec["question"],
                "refusal_ok": refusal_ok,
                "citation_coverage": coverage,
                "answer": got["answer"],
                "contexts": got["contexts"],
            }
        )

    refusal_rows = [r for r, rec in zip(rows, records, strict=False) if rec.get("expect_refusal")]
    grounded_rows = [
        r for r, rec in zip(rows, records, strict=False) if not rec.get("expect_refusal")
    ]

    summary = {
        "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "embedder": "all-MiniLM-L6-v2",
        "llm_provider": cfg.provider,
        "judge_provider": getattr(judge, "provider", cfg.judge_provider),
        "chunk_target_tokens": cfg.chunk_target_tokens,
        "chunk_overlap_tokens": cfg.chunk_overlap_tokens,
        "top_k": cfg.top_k,
        "metrics": {
            "refusal_accuracy": _mean([r["refusal_ok"] for r in refusal_rows]),
            "citation_coverage": _mean([r["citation_coverage"] for r in grounded_rows]),
        },
        "per_question": rows,
        "note": (
            "faithfulness/relevancy are judge-based; "
            "run with a real provider key for meaningful numbers."
        ),
    }

    from evals.metrics import judge_faithfulness, judge_gold_coverage, judge_relevancy

    faith = [
        judge_faithfulness(judge, r["question"], r["answer"], r["contexts"]) for r in grounded_rows
    ]
    relev = [judge_relevancy(judge, r["question"], r["answer"]) for r in grounded_rows]
    summary["metrics"]["faithfulness"] = _mean([f for f in faith if f is not None])
    summary["metrics"]["answer_relevancy"] = _mean([v for v in relev if v is not None])

    # Reference coverage: how well does the answer cover the human-written gold answer?
    gold_by_id = {rec["id"]: rec.get("reference_answer", "") for rec in records}
    gold_scores = [
        judge_gold_coverage(judge, r["question"], gold_by_id.get(r["id"], ""), r["answer"])
        for r in grounded_rows
    ]
    summary["metrics"]["reference_coverage"] = _mean([g for g in gold_scores if g is not None])

    from evals.metrics import ragas_scores

    ragas = ragas_scores(
        [r["question"] for r in grounded_rows],
        [r["answer"] for r in grounded_rows],
        [r["contexts"] for r in grounded_rows],
    )
    if ragas:
        summary["metrics"]["ragas"] = ragas

    out = out_path or RESULTS_PATH
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"{'id':<14} {'refusal_ok':<11} {'coverage':<9}")
    for r in rows:
        print(f"{r['id']:<14} {str(r['refusal_ok']):<11} {r['citation_coverage']:<9.2f}")
    print()
    for k, v in summary["metrics"].items():
        if v is not None:
            print(f"{k:<20} {v:.2f}")
        else:
            print(f"{k:<20} n/a")
    print(f"\nResults written to {out}")

    # CI gate: fail the run if a metric drops below threshold.
    failures = _gate_failures(summary)
    if failures:
        print("\n[gate] FAILED thresholds:")
        for f in failures:
            print(f"  {f}")
        return 2
    return 0


def _gate_failures(summary: dict) -> list[str]:
    failures = []
    metrics = summary.get("metrics", {})
    min_faith = float(os.environ.get("RAG_EVALS_MIN_FAITHFULNESS", DEFAULT_MIN_FAITHFULNESS))
    min_relev = float(os.environ.get("RAG_EVALS_MIN_RELEVANCY", DEFAULT_MIN_RELEVANCY))
    faith = metrics.get("faithfulness")
    relev = metrics.get("answer_relevancy")
    if faith is not None and faith < min_faith:
        failures.append(f"faithfulness {faith:.2f} < {min_faith:.2f}")
    if relev is not None and relev < min_relev:
        failures.append(f"answer_relevancy {relev:.2f} < {min_relev:.2f}")
    return failures


def cache_path() -> Path:
    return CACHE_PATH


def _stub_provider():
    from rag.llm import StubProvider

    return StubProvider()


def _coverage(got: dict, rec: dict) -> float:
    from evals.metrics import citation_coverage

    n = len(got.get("contexts") or [])
    if not n:
        return 1.0 if rec.get("expect_refusal") else 0.0
    return citation_coverage(got["answer"], n)


def _mean(values: list) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


if __name__ == "__main__":
    os.chdir(EVALS_DIR.parent)
    raise SystemExit(run())
