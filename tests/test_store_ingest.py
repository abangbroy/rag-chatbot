from pathlib import Path

from rag.ingest import collect_files, format_report, ingest_all, scan_pii
from rag.store import DocumentStore, diff_manifest, file_signature, load_manifest, save_manifest
from tests.conftest import make_config, write_doc


def test_ingest_index_and_stats(tmp_path: Path, docs_dir: Path):
    cfg = make_config(tmp_path)
    from tests.conftest import FakeEmbedder

    report = ingest_all(cfg, embedder=FakeEmbedder(), store=DocumentStore(cfg.chroma_dir))
    assert report.indexed == ["handbook.md"]
    assert report.total_chunks > 0
    stats = DocumentStore(cfg.chroma_dir).stats()
    assert stats["documents"] == 1
    assert stats["chunks"] == report.total_chunks


def test_second_ingest_is_noop(tmp_path: Path, docs_dir: Path):
    cfg = make_config(tmp_path)
    from tests.conftest import FakeEmbedder

    store = DocumentStore(cfg.chroma_dir)
    ingest_all(cfg, embedder=FakeEmbedder(), store=store)
    report2 = ingest_all(cfg, embedder=FakeEmbedder(), store=store)
    assert report2.indexed == []
    assert report2.unchanged == 1
    assert "no changes" in format_report(report2)


def test_modified_file_reindexed(tmp_path: Path, docs_dir: Path):
    cfg = make_config(tmp_path)
    from tests.conftest import FakeEmbedder

    store = DocumentStore(cfg.chroma_dir)
    ingest_all(cfg, embedder=FakeEmbedder(), store=store)
    before = store.stats()["chunks"]
    write_doc(
        docs_dir, "handbook.md", "# Handbook\n\nnew completely different content about pricing"
    )
    report = ingest_all(cfg, embedder=FakeEmbedder(), store=store)
    assert report.indexed == ["handbook.md"]
    assert store.stats()["documents"] == 1
    assert store.stats()["chunks"] != before or report.total_chunks > 0


def test_deleted_file_chunks_removed(tmp_path: Path, docs_dir: Path):
    cfg = make_config(tmp_path)
    from tests.conftest import FakeEmbedder

    store = DocumentStore(cfg.chroma_dir)
    write_doc(docs_dir, "extra.txt", "extra content about snacks in the office kitchen")
    ingest_all(cfg, embedder=FakeEmbedder(), store=store)
    assert store.stats()["documents"] == 2
    (docs_dir / "extra.txt").unlink()
    report = ingest_all(cfg, embedder=FakeEmbedder(), store=store)
    assert report.removed == ["extra.txt"]
    assert store.stats()["documents"] == 1


def test_unsupported_file_skipped_with_reason(tmp_path: Path, docs_dir: Path):
    make_config(tmp_path)
    write_doc(docs_dir, "blob.bin", "binary")
    assert "blob.bin" not in collect_files(docs_dir)


def test_corrupt_manifest_triggers_rebuild(tmp_path: Path, docs_dir: Path):
    cfg = make_config(tmp_path)
    cfg.chroma_dir.mkdir(parents=True)
    (cfg.chroma_dir / "manifest.json").write_text("{not json", encoding="utf-8")
    assert load_manifest(cfg.chroma_dir) == {}
    from tests.conftest import FakeEmbedder

    report = ingest_all(cfg, embedder=FakeEmbedder(), store=DocumentStore(cfg.chroma_dir))
    assert report.indexed == ["handbook.md"]


def test_manifest_roundtrip_and_diff(tmp_path: Path):
    manifest = {"a.md": {"size": 10, "sha256": "abc"}}
    save_manifest(tmp_path, manifest)
    assert load_manifest(tmp_path) == manifest
    to_index, to_delete, unchanged = diff_manifest(
        {"a.md": {"size": 10, "sha256": "abc"}, "b.md": {"size": 5, "sha256": "def"}},
        manifest,
    )
    assert list(to_index) == ["b.md"]
    assert to_delete == []
    assert list(unchanged) == ["a.md"]
    to_index, to_delete, unchanged = diff_manifest({}, manifest)
    assert to_delete == ["a.md"]


def test_file_signature_changes_with_content(tmp_path: Path):
    p = write_doc(tmp_path, "doc.txt", "hello world")
    sig1 = file_signature(p)
    p.write_text("hello world!", encoding="utf-8")
    sig2 = file_signature(p)
    assert sig1["sha256"] != sig2["sha256"]
    assert sig1["size"] != sig2["size"]


def test_pii_scan_flags_personal_data(tmp_path: Path):
    text = "Contact me at alice@example.com or call +60 12-345 6789. NRIC 850101-14-5678."
    counts = scan_pii(text)
    assert counts["emails"] == 1
    assert counts["nric_ssn"] == 1
    assert "alice@example.com" in text  # sanity


def test_ingest_pii_warning(tmp_path: Path, docs_dir: Path):
    from tests.conftest import FakeEmbedder

    cfg = make_config(tmp_path)
    write_doc(docs_dir, "contacts.txt", "Email: bob@corp.example, phone 012-3456789")
    report = ingest_all(cfg, embedder=FakeEmbedder(), store=DocumentStore(cfg.chroma_dir))
    assert report.pii_warnings
    assert report.pii_warnings[0][0] == "contacts.txt"
    assert "WARNING" in format_report(report)
