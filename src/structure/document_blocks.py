"""Traceable document block splitting."""

from __future__ import annotations

import re
from dataclasses import dataclass


PAGE_RE = re.compile(r"【page_(\d{4})】")
ARTICLE_RE = re.compile(r"^(第[一二三四五六七八九十百千万零〇\d]+条)\s*(.*)$")
SECTION_RE = re.compile(r"^(第[一二三四五六七八九十百千万零〇\d]+[章节])\s*(.*)$")


@dataclass(frozen=True)
class DocumentBlock:
    domain: str
    doc_id: str
    block_id: str
    text: str
    heading: str = ""
    page: int | None = None
    kind: str = "paragraph"


def split_document_blocks(domain: str, doc_id: str, text: str) -> list[DocumentBlock]:
    """Split source text into page-aware blocks with stable block ids."""

    blocks: list[DocumentBlock] = []
    current_heading = ""
    for page, page_text in _iter_pages(text):
        buffer: list[str] = []
        buffer_heading = current_heading
        buffer_kind = "paragraph"

        def flush() -> None:
            nonlocal buffer, buffer_heading, buffer_kind
            content = "\n".join(line for line in buffer if line.strip()).strip()
            if not content:
                buffer = []
                buffer_kind = "paragraph"
                return
            block_index = len(blocks) + 1
            page_part = page if page is not None else 0
            blocks.append(
                DocumentBlock(
                    domain=domain,
                    doc_id=doc_id,
                    block_id=f"{doc_id}:p{page_part:04d}:b{block_index:04d}",
                    text=content,
                    heading=buffer_heading,
                    page=page,
                    kind=buffer_kind,
                )
            )
            buffer = []
            buffer_kind = "paragraph"

        for raw_line in page_text.splitlines():
            line = raw_line.strip()
            if not line:
                flush()
                continue
            if line.startswith("#"):
                flush()
                current_heading = line.lstrip("#").strip()
                buffer_heading = current_heading
                continue

            article_match = ARTICLE_RE.match(line)
            if domain == "regulatory" and article_match:
                flush()
                current_heading = article_match.group(1)
                buffer_heading = current_heading
                buffer_kind = "article"
                buffer.append(line)
                continue

            section_match = SECTION_RE.match(line)
            if section_match and len(line) <= 40:
                flush()
                current_heading = line
                buffer_heading = current_heading
                continue

            if not buffer:
                buffer_heading = current_heading
            buffer.append(line)

        flush()

    return blocks


def _iter_pages(text: str):
    matches = list(PAGE_RE.finditer(text))
    if not matches:
        yield None, text
        return

    for index, match in enumerate(matches):
        page = int(match.group(1))
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        yield page, text[start:end]

