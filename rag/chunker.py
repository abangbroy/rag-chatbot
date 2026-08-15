from __future__ import annotations

import re
from dataclasses import dataclass

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n{2,}")


@dataclass
class Chunk:
    text: str
    section: str
    title: str


def chunk_markdown(
    text: str, title: str, max_chars: int = 1600, overlap_chars: int = 256
) -> list[Chunk]:
    sections = _split_sections(text)
    chunks: list[Chunk] = []
    for section_name, body in sections:
        body = body.strip()
        if not body:
            continue
        section_label = section_name or title
        if len(body) <= max_chars:
            chunks.append(Chunk(body, section_label, title))
        else:
            for window in _windows(body, max_chars, overlap_chars):
                chunks.append(Chunk(window, section_label, title))
    if not chunks:
        for window in _windows(text.strip(), max_chars, overlap_chars):
            if window.strip():
                chunks.append(Chunk(window, title, title))
    return chunks


def _split_sections(text: str) -> list[tuple[str, str]]:
    matches = list(HEADING_RE.finditer(text))
    if not matches:
        return [("", text)]
    sections: list[tuple[str, str]] = []
    head = text[: matches[0].start()]
    if head.strip():
        sections.append(("", head))
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        sections.append((m.group(2).strip(), text[m.start() : end]))
    return sections


def _windows(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    sentences = [s.strip() for s in SENTENCE_RE.split(text) if s and s.strip()]
    pieces: list[str] = []
    for s in sentences:
        if len(s) > max_chars:
            pieces.extend(_hard_split(s, max_chars, overlap_chars))
        else:
            pieces.append(s)
    windows: list[str] = []
    current: list[str] = []
    size = 0
    for piece in pieces:
        if current and size + len(piece) + 1 > max_chars:
            windows.append(" ".join(current))
            tail: list[str] = []
            tsize = 0
            while current and tsize < overlap_chars:
                s = current.pop()
                tail.insert(0, s)
                tsize += len(s) + 1
            current, size = tail, tsize
        current.append(piece)
        size += len(piece) + 1
    if current:
        windows.append(" ".join(current))
    safe: list[str] = []
    for w in windows:
        if len(w) > max_chars:
            safe.extend(_hard_split(w, max_chars, overlap_chars))
        else:
            safe.append(w)
    return safe


def _hard_split(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    step = max(max_chars - overlap_chars, 1)
    return [text[i : i + max_chars] for i in range(0, len(text), step)]
