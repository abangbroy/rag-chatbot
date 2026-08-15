from __future__ import annotations

import logging
from pathlib import Path

from rag.config import AppConfig, llm_api_key, load_config
from rag.generator import AskResult, Generator
from rag.ingest import IngestReport, ingest_all
from rag.llm import LLMProvider, get_provider
from rag.retriever import Retriever
from rag.store import DocumentStore

log = logging.getLogger(__name__)


class Pipeline:
    def __init__(
        self,
        cfg: AppConfig,
        embedder=None,
        store: DocumentStore | None = None,
        provider: LLMProvider | None = None,
    ) -> None:
        self.cfg = cfg
        self._embedder = embedder
        self._provider = provider
        self.store = store or DocumentStore(cfg.chroma_dir)

    @property
    def embedder(self):
        if self._embedder is None:
            from rag.embedder import MiniLMEmbedder

            self._embedder = MiniLMEmbedder()
        return self._embedder

    @property
    def provider(self) -> LLMProvider:
        if self._provider is None:
            self._provider = get_provider(self.cfg)
        return self._provider

    def health(self) -> dict:
        stats = self.store.stats()
        key_ok = bool(llm_api_key(self.cfg)) or self.cfg.provider in {"stub", "ollama"}
        status = "ok" if stats["chunks"] > 0 and key_ok else "degraded"
        reason = None
        if stats["chunks"] == 0:
            reason = "index_empty"
        elif not key_ok:
            reason = "llm_key_missing"
        return {
            "status": status,
            "reason": reason,
            "indexed_documents": stats["documents"],
            "indexed_chunks": stats["chunks"],
            "embedder": "all-MiniLM-L6-v2",
            "llm_provider": self.cfg.provider,
        }

    def ask(self, question: str) -> AskResult:
        generator = Generator(Retriever(self.store, self.embedder), self.provider, self.cfg)
        return generator.ask(question)

    def stream(self, question: str):
        generator = Generator(Retriever(self.store, self.embedder), self.provider, self.cfg)
        yield from generator.stream(question)

    def reingest(self) -> IngestReport:
        return ingest_all(self.cfg, embedder=self._embedder, store=self.store)


def build_pipeline(
    root: Path | None = None,
    embedder=None,
    provider: LLMProvider | None = None,
) -> Pipeline:
    cfg = load_config(root)
    return Pipeline(cfg, embedder=embedder, provider=provider)
