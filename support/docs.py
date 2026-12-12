"""Load Markdown docs and split them into sections.

Sections follow the document's own headings instead of fixed-size windows:
support docs are already written in small topical chunks, and a heading
makes a much better citation than "characters 1200-1800".
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

HEADING_RE = re.compile(r"^(#{1,3})\s+(.*)$")
MAX_WORDS = 220


@dataclass
class Chunk:
    id: str          # e.g. "billing-and-refunds.md#refunds"
    doc: str         # file name
    title: str       # document title (the H1)
    heading: str     # section heading
    text: str

    @property
    def label(self) -> str:
        return f"{self.title} › {self.heading}" if self.heading != self.title else self.title


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def _split_long(text: str) -> list[str]:
    """Split an oversized section on blank lines, keeping parts under MAX_WORDS."""
    parts, current = [], []
    for para in re.split(r"\n\s*\n", text):
        if current and len(" ".join(current + [para]).split()) > MAX_WORDS:
            parts.append("\n\n".join(current))
            current = []
        current.append(para)
    if current:
        parts.append("\n\n".join(current))
    return parts


def chunk_markdown(name: str, markdown: str) -> list[Chunk]:
    title = Path(name).stem.replace("-", " ").capitalize()
    sections: list[tuple[str, list[str]]] = []
    heading = None

    for line in markdown.splitlines():
        match = HEADING_RE.match(line)
        if match:
            level, text = len(match.group(1)), match.group(2).strip()
            if level == 1:
                title = text
                heading = text
            else:
                heading = text
            sections.append((heading, []))
        elif sections:
            sections[-1][1].append(line)
        elif line.strip():
            sections.append((title, [line]))

    chunks = []
    seen: dict[str, int] = {}
    for heading, lines in sections:
        body = "\n".join(lines).strip()
        if not body:
            continue
        for i, part in enumerate(_split_long(body)):
            anchor = slugify(heading) + (f"-{i + 1}" if i else "")
            if anchor in seen:  # repeated heading in the same file
                seen[anchor] += 1
                anchor = f"{anchor}-{seen[anchor]}"
            else:
                seen[anchor] = 1
            chunks.append(Chunk(f"{name}#{anchor}", name, title, heading, part))
    return chunks


def load_docs(folder: str | Path) -> list[Chunk]:
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"docs folder not found: {folder}")
    chunks = []
    for path in sorted(folder.rglob("*.md")):
        if path.name.lower() == "readme.md":
            continue
        chunks.extend(chunk_markdown(path.relative_to(folder).as_posix(), path.read_text(encoding="utf-8")))
    if not chunks:
        raise ValueError(f"no Markdown content found in {folder}")
    return chunks
