from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from rag.chunker import chunk_markdown
from rag.config import AppConfig
from rag.loaders import is_supported, load_file
from rag.store import DocumentStore, diff_manifest, file_signature, load_manifest, save_manifest

log = logging.getLogger(__name__)

SKIP_PREFIXES = ("HOW_TO",)

# Lightweight PII heuristics to warn (not block) when indexing documents that
# may contain personal data which would be sent to an external LLM provider.
PII_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PII_PHONE_RE = re.compile(r"\b(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)[\s.-]?)?\d{3,4}[\s.-]?\d{3,4}\b")
PII_IC_RE = re.compile(r"\b\d{6}[-]\d{2}[-]\d{4}\b")
PII_NRIC_RE = re.compile(r"\b\d{6}[-]\d{2}[-]\d{4}\b")
PII_SSN_RE = re.compile(r"\b\d{3}[-]\d{2}[-]\d{4}\b")


def scan_pii(text: str) -> dict[str, int]:
    """Return counts of PII-like patterns found in a document (heuristic, not exhaustive)."""
    counts = {
        "emails": len(PII_EMAIL_RE.findall(text)),
        "phones": len(PII_PHONE_RE.findall(text)),
        "nric_ssn": len(PII_IC_RE.findall(text)),
    }
    return {k: v for k, v in counts.items() if v}


@dataclass
class IngestReport:
    indexed: list[str] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    unchanged: int = 0
    total_chunks: int = 0
    pii_warnings: list[tuple[str, dict]] = field(default_factory=list)


def collect_files(documents_dir: Path) -> dict[str, dict]:
    if not documents_dir.exists():
        return {}
    files = {}
    for p in sorted(documents_dir.iterdir()):
        if not p.is_file() or p.name.startswith(".") or p.name.startswith(SKIP_PREFIXES):
            continue
        if not is_supported(p):
            continue
        files[p.name] = file_signature(p)
    return files


def ingest_all(
    cfg: AppConfig,
    embedder=None,
    store: DocumentStore | None = None,
) -> IngestReport:
    if embedder is None:
        from rag.embedder import MiniLMEmbedder

        embedder = MiniLMEmbedder()
    if store is None:
        store = DocumentStore(cfg.chroma_dir)

    report = IngestReport()
    current = collect_files(cfg.documents_dir)
    manifest = load_manifest(cfg.chroma_dir)
    to_index, to_delete, unchanged = diff_manifest(current, manifest)
    report.unchanged = len(unchanged)

    for name in to_delete:
        removed = store.delete_by_source(name)
        report.removed.append(name)
        log.info("removed %d chunks for deleted file %s", removed, name)

    for name, info in sorted(to_index.items()):
        loaded = load_file(cfg.documents_dir / name)
        if not loaded.ok:
            report.skipped.append((name, loaded.error))
            log.warning("skipped %s: %s", name, loaded.error)
            continue
        pii = scan_pii(loaded.text)
        if pii:
            report.pii_warnings.append((name, pii))
            log.warning(
                "potential personal data in %s: %s — this text will be sent to the LLM provider",
                name,
                pii,
            )
        t0 = time.perf_counter()
        chunks = chunk_markdown(
            loaded.text, loaded.title, cfg.chunk_target_chars, cfg.chunk_overlap_chars
        )
        if not chunks:
            report.skipped.append((name, "no content extracted - skipped"))
            continue
        embeddings = embedder.embed([c.text for c in chunks])
        store.delete_by_source(name)
        store.upsert(
            ids=[f"{name}::{i}" for i in range(len(chunks))],
            embeddings=embeddings,
            documents=[c.text for c in chunks],
            metadatas=[
                {
                    "source_file": name,
                    "title": loaded.title,
                    "section": c.section,
                    "char_count": len(c.text),
                }
                for c in chunks
            ],
        )
        manifest = {**{k: v for k, v in manifest.items() if k != name}, name: info}
        report.indexed.append(name)
        report.total_chunks += len(chunks)
        log.info("indexed %s (%d chunks, %.1fs)", name, len(chunks), time.perf_counter() - t0)

    next_manifest = {**unchanged, **{n: current[n] for n in report.indexed}}
    save_manifest(cfg.chroma_dir, next_manifest)
    return report


def format_report(report: IngestReport) -> str:
    lines = []
    if report.indexed:
        lines.append(f"indexed: {', '.join(report.indexed)}")
    if report.removed:
        lines.append(f"removed: {', '.join(report.removed)}")
    if report.skipped:
        for name, reason in report.skipped:
            lines.append(f"skipped {name}: {reason}")
    if report.unchanged and not report.indexed and not report.removed and not report.skipped:
        lines.append(f"no changes ({report.unchanged} documents unchanged)")
    lines.append(f"{report.total_chunks} chunks written")
    if report.pii_warnings:
        lines.append("WARNING: potential personal data found in:")
        for name, counts in report.pii_warnings:
            lines.append(f"  {name}: {counts}")
        lines.append("This text will be sent to your LLM provider. Review before proceeding.")
    return "\n".join(lines)
