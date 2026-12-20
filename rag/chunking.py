"""Split contract text into chunks, keeping each chunk's exact character position.

Positions matter: CUAD tells us where lawyers highlighted each clause (character offsets),
so a chunk is "relevant" to a question when its [start, end) range overlaps a highlight.

Two strategies to compare:
  fixed      every `size` characters, stepping back `overlap` characters each time
  recursive  split on the document's own structure first (blank lines, then lines,
             then sentences), then pack those pieces into chunks of up to `size`
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# A heading is a short line such as "ARTICLE 5", "12. TERMINATION" or "RECITALS".
HEADING = re.compile(
    r"^\s*((ARTICLE|SECTION)\s+[\dIVXLC]+.*|\d{1,2}(\.\d{1,2})*\.?\s+[A-Z][A-Za-z ,&\-]{2,60}|[A-Z][A-Z ,&\-]{3,60})\s*$"
)


@dataclass
class Chunk:
    index: int
    start: int      # character offset where the chunk begins in the contract
    end: int        # character offset just past the end
    text: str
    section: str | None


def find_sections(text: str) -> list[tuple[int, str]]:
    """Return (offset, heading) for every line that looks like a heading."""
    out, pos = [], 0
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if 3 <= len(stripped) <= 80 and HEADING.match(stripped):
            out.append((pos, re.sub(r"\s+", " ", stripped)))
        pos += len(line)
    return out


def section_at(sections: list[tuple[int, str]], offset: int) -> str | None:
    """The nearest heading at or before `offset`."""
    current = None
    for pos, name in sections:
        if pos > offset:
            break
        current = name
    return current


def fixed_chunks(text: str, size: int, overlap: int) -> list[tuple[int, int]]:
    """Character windows: [0, size), [size - overlap, 2*size - overlap), ..."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    spans, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        spans.append((start, end))
        if end == len(text):
            break
        start = end - overlap
    return spans


# Separators from coarse to fine: paragraph break, line break, sentence end, space.
SEPARATORS = [r"\n\s*\n", r"\n", r"(?<=[.;:])\s+", r" "]


def _pieces(text: str, start: int, end: int, size: int, level: int = 0) -> list[tuple[int, int]]:
    """Recursively split [start, end) on the coarsest separator until each piece fits in `size`."""
    if end - start <= size or level >= len(SEPARATORS):
        return [(start, end)]
    pieces, cursor = [], start
    for m in re.finditer(SEPARATORS[level], text[start:end]):
        cut = start + m.end()
        pieces.append((cursor, cut))
        cursor = cut
    pieces.append((cursor, end))
    out = []
    for s, e in pieces:
        if e - s > size:
            out.extend(_pieces(text, s, e, size, level + 1))
        elif e > s:
            out.append((s, e))
    return out


def recursive_chunks(text: str, size: int, overlap: int) -> list[tuple[int, int]]:
    """Pack structural pieces into chunks of up to `size`, starting each new chunk with
    roughly `overlap` characters from the end of the previous one."""
    pieces = _pieces(text, 0, len(text), size)
    spans, cur_start, cur_end = [], None, None
    for s, e in pieces:
        if cur_start is None:
            cur_start, cur_end = s, e
        elif e - cur_start <= size:
            cur_end = e
        else:
            spans.append((cur_start, cur_end))
            cur_start = max(s - overlap, cur_end - overlap, cur_start + 1)
            cur_end = e
    if cur_start is not None:
        spans.append((cur_start, cur_end))
    return spans


def chunk_text(text: str, strategy: str, size: int, overlap: int) -> list[Chunk]:
    spans = fixed_chunks(text, size, overlap) if strategy == "fixed" else recursive_chunks(text, size, overlap)
    sections = find_sections(text)
    chunks = []
    for s, e in spans:
        body = text[s:e]
        if not body.strip():
            continue
        chunks.append(Chunk(len(chunks), s, e, body, section_at(sections, s)))
    return chunks