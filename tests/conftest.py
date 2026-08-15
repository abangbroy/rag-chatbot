from __future__ import annotations

import hashlib
import math
from pathlib import Path

import pytest

from rag.config import AppConfig
from rag.embedder import Embedder
from rag.llm import StubProvider
from rag.pipeline import Pipeline
from rag.store import DocumentStore

DIM = 64


class FakeEmbedder:
    """Deterministic bag-of-words hashing embedder - similar texts -> similar vectors."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._one(t) for t in texts]

    def _one(self, text: str) -> list[float]:
        vec = [0.0] * DIM
        for word in text.lower().split():
            token = "".join(ch for ch in word if ch.isalnum())
            if not token:
                continue
            idx = int(hashlib.md5(token.encode()).hexdigest()[:8], 16) % DIM
            vec[idx] += 1.0
        norm = math.sqrt(sum(v * v for v in vec))
        if norm:
            vec = [v / norm for v in vec]
        return vec


def make_config(tmp_path: Path, **overrides) -> AppConfig:
    defaults = dict(root=tmp_path, provider="stub", refusal_similarity_threshold=0.30)
    defaults.update(overrides)
    return AppConfig(**defaults)


def make_pipeline(cfg: AppConfig, embedder: Embedder | None = None) -> Pipeline:
    store = DocumentStore(cfg.chroma_dir)
    return Pipeline(cfg, embedder=embedder or FakeEmbedder(), store=store, provider=StubProvider())


def write_doc(docs_dir: Path, name: str, content: str) -> Path:
    docs_dir.mkdir(parents=True, exist_ok=True)
    path = docs_dir / name
    path.write_text(content, encoding="utf-8")
    return path


ONBOARDING_DOC = """# Employee Handbook

Welcome to the company handbook. This guide covers everything you need.

## Onboarding

New employees complete onboarding in the first week. Onboarding includes
laptop setup, account creation, and meeting the team. The onboarding
checklist is reviewed by your manager on day five.

## Leave Policy

Employees receive 20 days of annual leave. Leave requests go through the
HR portal and need manager approval at least three days in advance.
"""


@pytest.fixture
def docs_dir(tmp_path: Path) -> Path:
    d = tmp_path / "documents"
    d.mkdir()
    write_doc(d, "handbook.md", ONBOARDING_DOC)
    return d


@pytest.fixture
def cfg(tmp_path: Path, docs_dir: Path) -> AppConfig:
    return make_config(tmp_path)
