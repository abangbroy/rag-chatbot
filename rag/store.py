from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path

log = logging.getLogger(__name__)

MANIFEST_VERSION = 2
SCHEMA_VERSION = 2


def manifest_path(chroma_dir: Path) -> Path:
    return chroma_dir / "manifest.json"


def file_signature(path: Path, chunk_size: int = 1 << 16) -> dict:
    """Content-based file signature: size + sha256 of the first chunks of the file."""
    import hashlib

    h = hashlib.sha256()
    size = 0
    with path.open("rb") as fh:
        while True:
            block = fh.read(chunk_size)
            if not block:
                break
            h.update(block)
            size += len(block)
    return {"size": size, "sha256": h.hexdigest()}


def load_manifest(chroma_dir: Path) -> dict[str, dict]:
    path = manifest_path(chroma_dir)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("_version") == MANIFEST_VERSION:
            return {k: v for k, v in data.items() if not k.startswith("_")}
    except (json.JSONDecodeError, OSError) as exc:
        log.warning("{%s: %s}", "error_type", type(exc).__name__)
    return {}


def save_manifest(chroma_dir: Path, manifest: dict[str, dict]) -> None:
    chroma_dir.mkdir(parents=True, exist_ok=True)
    payload = {"_version": MANIFEST_VERSION, **manifest}
    tmp = manifest_path(chroma_dir).with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, manifest_path(chroma_dir))


def diff_manifest(
    current: dict[str, dict], manifest: dict[str, dict]
) -> tuple[dict[str, dict], list[str], dict[str, dict]]:
    """Returns (to_index, to_delete, unchanged)."""
    to_index = {p: info for p, info in current.items() if manifest.get(p) != info}
    to_delete = [p for p in manifest if p not in current]
    unchanged = {p: info for p, info in current.items() if manifest.get(p) == info}
    return to_index, to_delete, unchanged


class DocumentStore:
    def __init__(self, path: Path, collection_name: str = "documents") -> None:
        import chromadb

        self.path = path
        self.client = chromadb.PersistentClient(path=str(path))
        self.collection_name = collection_name
        existing = None
        try:
            existing = self.client.get_collection(collection_name)
        except Exception:
            existing = None
        if (
            existing is not None
            and (existing.metadata or {}).get("schema_version") != SCHEMA_VERSION
        ):
            log.info("schema_version mismatch -> rebuilding collection")
            self.client.delete_collection(collection_name)
            existing = None
        if existing is None:
            existing = self.client.get_or_create_collection(
                collection_name,
                metadata={"hnsw:space": "cosine", "schema_version": SCHEMA_VERSION},
            )
        self.collection = existing
        self._lock = threading.RLock()

    def upsert(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict],
    ):
        if not ids:
            return
        with self._lock:
            self.collection.upsert(
                ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas
            )

    def delete_by_source(self, source_file: str) -> int:
        with self._lock:
            try:
                found = self.collection.get(where={"source_file": source_file})
            except Exception:
                return 0
            ids = found.get("ids") or []
            if ids:
                self.collection.delete(ids=ids)
            return len(ids)

    def query(self, embedding: list[float], top_k: int) -> list[dict]:
        with self._lock:
            res = self.collection.query(
                query_embeddings=[embedding],
                n_results=top_k,
                include=["documents", "metadatas", "distances"],
            )
        out = []
        for i, cid in enumerate(res["ids"][0]):
            distance = res["distances"][0][i]
            out.append(
                {
                    "chunk_id": cid,
                    "text": res["documents"][0][i],
                    "metadata": res["metadatas"][0][i],
                    "similarity": 1.0 - float(distance),
                }
            )
        return out

    def stats(self) -> dict:
        count = self.collection.count()
        sources: set[str] = set()
        if count:
            try:
                with self._lock:
                    data = self.collection.get(include=["metadatas"])
                sources = {m["source_file"] for m in data["metadatas"]}
            except Exception as exc:  # noqa: BLE001
                log.warning("stats failed: %s", type(exc).__name__)
        return {"chunks": count, "documents": len(sources)}
