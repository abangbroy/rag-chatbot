from pathlib import Path

from rag.loaders import load_file
from tests.conftest import write_doc


def test_load_markdown_strips_front_matter(tmp_path: Path):
    write_doc(
        tmp_path,
        "note.md",
        "---\ntitle: meta\n---\n# Real Title\n\nBody text here.",
    )
    doc = load_file(tmp_path / "note.md")
    assert doc.ok
    assert doc.title == "Real Title"
    assert "meta" not in doc.text
    assert "Body text here." in doc.text


def test_load_txt(tmp_path: Path):
    write_doc(tmp_path, "note.txt", "plain text content")
    doc = load_file(tmp_path / "note.txt")
    assert doc.ok
    assert doc.text == "plain text content"
    assert doc.title == "note"


def test_pdf_without_extra_gives_install_hint(tmp_path: Path):
    write_doc(tmp_path, "report.pdf", "%PDF-1.4 not really a pdf")
    doc = load_file(tmp_path / "report.pdf")
    assert not doc.ok
    assert doc.error is not None
    assert 'pip install ".[docs]"' in doc.error or "could not read" in doc.error


def test_unknown_extension_skipped(tmp_path: Path):
    write_doc(tmp_path, "data.xyz", "stuff")
    doc = load_file(tmp_path / "data.xyz")
    assert not doc.ok
    assert "unsupported format" in doc.error


def test_empty_file_skipped(tmp_path: Path):
    write_doc(tmp_path, "empty.md", "")
    doc = load_file(tmp_path / "empty.md")
    assert not doc.ok
    assert "empty" in doc.error
