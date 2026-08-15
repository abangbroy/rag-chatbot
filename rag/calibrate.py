"""Calibrate the refusal similarity threshold against real embeddings.

The refusal threshold (default 0.30) is the single most important retrieval
setting and was previously a guess. This tool measures the actual similarity
distribution of your corpus so you can pick a threshold with evidence:

    python main.py --calibrate
    # -> prints on-topic vs off-topic similarity stats + a suggested threshold
"""

from __future__ import annotations

import logging
import statistics
from pathlib import Path

from rag.config import load_config
from rag.embedder import MiniLMEmbedder
from rag.ingest import collect_files, ingest_all
from rag.store import DocumentStore

log = logging.getLogger(__name__)

ON_TOPIC_QUERIES = [
    "What is the main topic?",
    "Summarize the key points.",
    "What are the important instructions?",
    "Give me an overview of this document.",
    "What terms are defined here?",
]
OFF_TOPIC_QUERIES = [
    "What is the weather tomorrow?",
    "Who won the 2022 World Cup?",
    "Tell me a recipe for pasta.",
    "What is the capital of France?",
    "Explain quantum physics.",
]


def calibrate(root: Path | None = None, embedder=None) -> int:
    from rag.config import setup_logging

    setup_logging(root or Path.cwd())
    cfg = load_config(root)
    store = DocumentStore(cfg.chroma_dir)

    # Make sure something is indexed (cheap if already indexed).
    current = collect_files(cfg.documents_dir)
    if not current:
        print("No documents found in documents/. Add files first, then re-run.")
        return 1
    report = ingest_all(cfg, store=store, embedder=embedder)
    if report.indexed:
        print(f"Indexed {len(report.indexed)} document(s) before calibrating.\n")
    elif report.unchanged:
        print(f"Index already up to date ({report.unchanged} documents).\n")
    else:
        print("Index is current.\n")

    embedder = embedder or MiniLMEmbedder()
    retriever = __import__("rag.retriever", fromlist=["Retriever"]).Retriever(store, embedder)

    on_sims: list[float] = []
    off_sims: list[float] = []
    for q in ON_TOPIC_QUERIES:
        res = retriever.retrieve(q, top_k=1)
        if res:
            on_sims.append(res[0].similarity)
    for q in OFF_TOPIC_QUERIES:
        res = retriever.retrieve(q, top_k=1)
        if res:
            off_sims.append(res[0].similarity)

    print(
        f"On-topic top similarity  : n={len(on_sims)} mean={_mean(on_sims):.3f} "
        f"min={_min(on_sims):.3f} max={_max(on_sims):.3f}"
    )
    print(
        f"Off-topic top similarity : n={len(off_sims)} mean={_mean(off_sims):.3f} "
        f"min={_min(off_sims):.3f} max={_max(off_sims):.3f}"
    )
    print()

    if not on_sims or not off_sims:
        print("Could not measure both distributions. Check your corpus.")
        return 1

    # Suggest a threshold that separates the two distributions (midpoint of the
    # worst on-topic and best off-topic; clamped to [0,1]).
    worst_on = min(on_sims)
    best_off = max(off_sims)
    if worst_on <= best_off:
        suggestion = worst_on * 0.8  # below the worst on-topic -> fewer false refusals
        print(
            f"Distributions overlap (worst on-topic {worst_on:.3f} <= "
            f"best off-topic {best_off:.3f}).\n"
            f"Suggested threshold: {suggestion:.3f} "
            "(may still mis-classify; consider a better embedder)."
        )
    else:
        suggestion = (worst_on + best_off) / 2
        print(
            f"Suggested threshold: {suggestion:.3f} "
            f"(midpoint: worst on-topic {worst_on:.3f}, best off-topic {best_off:.3f})"
        )
    print(f"\nSet it in config.yaml:  rag:\n  refusal_similarity_threshold: {suggestion:.3f}")
    return 0


def _mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def _min(values: list[float]) -> float:
    return min(values) if values else 0.0


def _max(values: list[float]) -> float:
    return max(values) if values else 0.0
