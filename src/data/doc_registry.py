"""Document registry for locating contest documents by domain and doc_id."""

from __future__ import annotations

from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Iterable, Optional


@dataclass(frozen=True)
class DocumentSource:
    """A located document source."""

    domain: str
    doc_id: str
    path: Path
    kind: str

    @property
    def readable(self) -> bool:
        return self.kind in {"processed_markdown", "raw_text", "raw_html"}


class _HTMLTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        text = data.strip()
        if text:
            self.parts.append(text)

    def text(self) -> str:
        return "\n".join(self.parts)


class DocumentRegistry:
    """Locate processed and raw contest documents.

    Processed Markdown is preferred because it is directly readable by the
    answer pipeline. Raw PDFs are returned as located but unreadable so coverage
    checks can distinguish "needs preprocessing" from "missing".
    """

    def __init__(self, raw_dir: Path | str, processed_dir: Path | str) -> None:
        self.raw_dir = Path(raw_dir)
        self.processed_dir = Path(processed_dir)

    def find(self, domain: str, doc_id: str) -> Optional[DocumentSource]:
        doc_id = str(doc_id)
        processed = self._find_processed(domain, doc_id)
        if processed:
            return processed
        return self._find_raw(domain, doc_id)

    def read_text(self, source: DocumentSource) -> str:
        if source.kind == "processed_markdown":
            pages = sorted(source.path.glob("page_*.md"))
            return "\n\n".join(p.read_text(encoding="utf-8") for p in pages)
        if source.kind == "raw_text":
            return source.path.read_text(encoding="utf-8")
        if source.kind == "raw_html":
            parser = _HTMLTextExtractor()
            parser.feed(source.path.read_text(encoding="utf-8", errors="ignore"))
            return parser.text()
        if source.kind == "raw_pdf":
            return self._read_pdf_text(source.path)
        return ""

    def check_question_coverage(self, questions: Iterable[dict]) -> dict:
        missing: list[dict[str, str]] = []
        unreadable: list[dict[str, str]] = []
        total_refs = 0
        located_refs = 0
        readable_refs = 0

        for question in questions:
            qid = str(question.get("qid", ""))
            domain = str(question.get("domain", ""))
            for doc_id_value in question.get("doc_ids", []):
                doc_id = str(doc_id_value)
                total_refs += 1
                source = self.find(domain, doc_id)
                ref = {"qid": qid, "domain": domain, "doc_id": doc_id}
                if source is None:
                    missing.append(ref)
                    continue
                located_refs += 1
                if source.readable:
                    readable_refs += 1
                else:
                    unreadable.append(ref)

        return {
            "total_refs": total_refs,
            "located_refs": located_refs,
            "readable_refs": readable_refs,
            "missing": missing,
            "unreadable": unreadable,
        }

    def _find_processed(self, domain: str, doc_id: str) -> Optional[DocumentSource]:
        domain_dir = self.processed_dir / domain
        candidates = [domain_dir / doc_id]
        if doc_id.isdigit():
            candidates.extend([domain_dir / doc_id.zfill(2), domain_dir / str(int(doc_id))])

        for path in candidates:
            if path.is_dir() and any(path.glob("page_*.md")):
                return DocumentSource(domain, doc_id, path, "processed_markdown")

        if domain_dir.is_dir():
            normalized = doc_id.lstrip("0") or doc_id
            for child in domain_dir.iterdir():
                child_norm = child.name.lstrip("0") or child.name
                if child.is_dir() and child_norm == normalized and any(child.glob("page_*.md")):
                    return DocumentSource(domain, doc_id, child, "processed_markdown")
        return None

    def _read_pdf_text(self, path: Path) -> str:
        try:
            import pymupdf
        except ImportError:
            import fitz as pymupdf

        doc = pymupdf.open(path)
        try:
            pages = []
            for page_index, page in enumerate(doc, start=1):
                text = page.get_text("text").strip()
                if text:
                    pages.append(f"【page_{page_index:04d}】\n{text}")
            return "\n\n".join(pages)
        finally:
            doc.close()

    def _find_raw(self, domain: str, doc_id: str) -> Optional[DocumentSource]:
        domain_dir = self.raw_dir / domain
        if not domain_dir.exists():
            return None

        for suffix, kind in (
            (".txt", "raw_text"),
            (".html", "raw_html"),
            (".htm", "raw_html"),
            (".pdf", "raw_pdf"),
            (".PDF", "raw_pdf"),
        ):
            direct = domain_dir / f"{doc_id}{suffix}"
            if direct.is_file():
                return DocumentSource(domain, doc_id, direct, kind)

        for path in domain_dir.rglob("*"):
            if not path.is_file() or path.stem != doc_id:
                continue
            suffix = path.suffix.lower()
            if suffix == ".txt":
                kind = "raw_text"
            elif suffix in {".html", ".htm"}:
                kind = "raw_html"
            elif suffix == ".pdf":
                kind = "raw_pdf"
            else:
                continue
            return DocumentSource(domain, doc_id, path, kind)

        return None
