from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

BUILTIN_FORMATS = {".md", ".markdown", ".txt"}
EXTRA_FORMATS = {
    ".pdf": "pypdf",
    ".docx": "python-docx",
    ".html": "beautifulsoup4",
    ".htm": "beautifulsoup4",
}
EXTRA_INSTALL_HINT = 'pip install ".[docs]"'

FRONT_MATTER_RE = re.compile(r"\A---\s*\n.*?\n---\s*\n", re.DOTALL)


@dataclass
class LoadedDoc:
    path: Path
    title: str
    text: str
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


def is_supported(path: Path) -> bool:
    return path.suffix.lower() in BUILTIN_FORMATS | set(EXTRA_FORMATS)


def load_file(path: Path) -> LoadedDoc:
    ext = path.suffix.lower()
    if ext not in BUILTIN_FORMATS and ext not in EXTRA_FORMATS:
        return LoadedDoc(path, path.stem, "", f"unsupported format '{ext}' - skipped")
    try:
        if ext in BUILTIN_FORMATS:
            text = path.read_text(encoding="utf-8")
            text = FRONT_MATTER_RE.sub("", text)
            title = _md_title(text, fallback=path.stem)
        elif ext == ".pdf":
            text, title = _load_pdf(path)
        elif ext == ".docx":
            text, title = _load_docx(path)
        else:
            text, title = _load_html(path)
    except ImportError:
        return LoadedDoc(
            path,
            path.stem,
            "",
            f"'{ext}' support needs one extra install: {EXTRA_INSTALL_HINT} - file skipped",
        )
    except Exception as exc:  # noqa: BLE001
        return LoadedDoc(
            path, path.stem, "", f"could not read file ({type(exc).__name__}) - skipped"
        )
    if not text.strip():
        return LoadedDoc(path, path.stem, "", "file is empty - skipped")
    return LoadedDoc(path, title, text)


def _md_title(text: str, fallback: str) -> str:
    for line in text.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return fallback


def _load_pdf(path: Path) -> tuple[str, str]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = [(page.extract_text() or "") for page in reader.pages]
    title = (Path(path).stem).replace("_", " ").replace("-", " ")
    return "\n\n".join(pages), title


def _load_docx(path: Path) -> tuple[str, str]:
    import docx

    doc = docx.Document(str(path))
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    title = paragraphs[0][:120] if paragraphs else path.stem
    return "\n\n".join(paragraphs), title


def _load_html(path: Path) -> tuple[str, str]:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="ignore"), "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    title = soup.title.string.strip() if soup.title and soup.title.string else path.stem
    text = re.sub(r"\n{3,}", "\n\n", soup.get_text(separator="\n"))
    return text, title
