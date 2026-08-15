from __future__ import annotations

from dataclasses import dataclass

from rag.store import DocumentStore


@dataclass
class Retrieved:
    chunk_id: str
    text: str
    similarity: float
    source_file: str
    title: str
    section: str

    @property
    def snippet(self) -> str:
        return self.text[:200].strip()


class Retriever:
    def __init__(self, store: DocumentStore, embedder) -> None:
        self.store = store
        self.embedder = embedder

    def retrieve(self, query: str, top_k: int) -> list[Retrieved]:
        embedding = self.embedder.embed([query])[0]
        results = self.store.query(embedding, top_k)
        return [
            Retrieved(
                chunk_id=r["chunk_id"],
                text=r["text"],
                similarity=r["similarity"],
                source_file=r["metadata"].get("source_file", ""),
                title=r["metadata"].get("title", ""),
                section=r["metadata"].get("section", ""),
            )
            for r in results
        ]
