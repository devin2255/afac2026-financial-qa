"""Deterministic hybrid retrieval for financial QA evidence selection."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable


DOMAIN_TERMS = [
    "营业收入",
    "归属于上市公司股东的净利润",
    "经营活动产生的现金流量净额",
    "研发投入",
    "责任免除",
    "保险责任",
    "现金价值",
    "身故保险金",
    "等待期",
    "免赔额",
    "退保",
    "特别决议",
    "普通决议",
    "股东会",
    "股东大会",
    "募集资金",
    "发行人",
    "发行规模",
    "主体信用评级",
    "受托管理人",
]

TOKEN_RE = re.compile(
    r"\d+(?:\.\d+)?%?|第[一二三四五六七八九十百千万\d]+[章节条款]?|[A-Za-z][A-Za-z0-9_.-]*|[\u4e00-\u9fff]{2,}"
)


@dataclass(frozen=True)
class DocumentChunk:
    doc_id: str
    chunk_id: str
    text: str
    heading: str = ""


@dataclass(frozen=True)
class SearchResult:
    chunk: DocumentChunk
    score: float
    matched_terms: tuple[str, ...]


def extract_query_terms(query: str) -> list[str]:
    """Extract searchable terms using split-by-stopwords and n-grams."""
    terms: list[str] = []
    
    # Match numbers, percentages, articles, and English words
    for match in re.finditer(r"\d+(?:\.\d+)?%?|第[一二三四五六七八九十百千万\d]+[章节条款]?|[A-Za-z][A-Za-z0-9_.-]*", query):
        term = match.group(0).strip()
        if len(term) >= 2 and term not in terms:
            terms.append(term)
            
    # Split Chinese text by stop words/punctuation and add as terms
    stops = r"[^\u4e00-\u9fff]+|[的了和在中是与及对于为或者，。？！、：；（）《》“”‘’]"
    phrases = re.split(stops, query)
    for phrase in phrases:
        phrase = phrase.strip()
        if len(phrase) >= 2 and phrase not in terms:
            terms.append(phrase)
            # Add sliding window sub-phrases of length 3 and 4 to help fuzzy matching
            if len(phrase) >= 4:
                for i in range(len(phrase) - 2):
                    sub = phrase[i:i+3]
                    if sub not in terms:
                        terms.append(sub)
                for i in range(len(phrase) - 3):
                    sub = phrase[i:i+4]
                    if sub not in terms:
                        terms.append(sub)

    for term in DOMAIN_TERMS:
        if term in query and term not in terms:
            terms.append(term)

    return terms


def chunk_text(
    text: str,
    doc_id: str,
    chunk_size: int = 900,
    overlap: int = 120,
) -> list[DocumentChunk]:
    """Split text into stable chunks while carrying the nearest heading."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[DocumentChunk] = []
    current = ""
    current_heading = ""
    last_heading = ""

    def flush() -> None:
        nonlocal current, current_heading
        if not current.strip():
            return
        chunk_id = f"{doc_id}#{len(chunks):04d}"
        chunks.append(DocumentChunk(doc_id=doc_id, chunk_id=chunk_id, text=current.strip(), heading=current_heading))
        if overlap > 0 and len(current) > overlap:
            current = current[-overlap:]
            current_heading = last_heading
        else:
            current = ""
            current_heading = last_heading

    for paragraph in paragraphs:
        first_line = paragraph.splitlines()[0].strip()
        new_heading = ""
        if first_line.startswith("#"):
            new_heading = first_line.lstrip("#").strip()
        elif re.match(r"^第[一二三四五六七八九十百千万\d]+[章节条款]", first_line):
            new_heading = first_line[:40]

        if new_heading and current:
            flush()
        if new_heading:
            last_heading = new_heading
            if not current:
                current_heading = new_heading

        paragraph_heading = last_heading
        if current and len(current) + len(paragraph) + 2 > chunk_size:
            flush()
        if not current_heading:
            current_heading = paragraph_heading
        current = f"{current}\n\n{paragraph}" if current else paragraph

        while len(current) > chunk_size * 1.5:
            head = current[:chunk_size]
            chunk_id = f"{doc_id}#{len(chunks):04d}"
            chunks.append(DocumentChunk(doc_id=doc_id, chunk_id=chunk_id, text=head.strip(), heading=current_heading))
            current = current[max(0, chunk_size - overlap):]
            current_heading = paragraph_heading

    flush()
    return chunks


class HybridRetriever:
    """Score chunks with exact term, numeric/year, and heading matches."""

    def __init__(self, chunks: Iterable[DocumentChunk]) -> None:
        self.chunks = list(chunks)

    def search(self, query: str, top_k: int = 5, top_k_per_doc: int = 3) -> list[SearchResult]:
        terms = extract_query_terms(query)
        results: list[SearchResult] = []
        for chunk in self.chunks:
            score, matched = self._score(chunk, terms)
            if score > 0:
                results.append(SearchResult(chunk=chunk, score=score, matched_terms=tuple(matched)))
        
        # Group by doc_id to ensure diversity
        doc_results: dict[str, list[SearchResult]] = {}
        for r in results:
            doc_results.setdefault(r.chunk.doc_id, []).append(r)
            
        final_results = []
        for doc_id, doc_list in doc_results.items():
            doc_list.sort(key=lambda item: (-item.score, item.chunk.chunk_id))
            final_results.extend(doc_list[:top_k_per_doc])
            
        final_results.sort(key=lambda item: (-item.score, item.chunk.chunk_id))
        return final_results[:top_k]

    def _score(self, chunk: DocumentChunk, terms: list[str]) -> tuple[float, list[str]]:
        text = chunk.text.lower()
        heading = chunk.heading.lower()
        score = 0.0
        matched: list[str] = []

        for term in terms:
            term_l = term.lower()
            text_hits = text.count(term_l)
            heading_hits = heading.count(term_l)
            if text_hits == 0 and heading_hits == 0:
                continue
            matched.append(term)
            
            # Use term frequency saturation to prevent single-term dominance (like BM25)
            tf_text = text_hits / (text_hits + 2.0)
            tf_heading = heading_hits / (heading_hits + 1.0)
            
            # Keywords and domain terms are more important than pure numbers
            weight = 3.0
            if term in DOMAIN_TERMS:
                weight = 6.0
            elif any(ch.isdigit() for ch in term):
                weight = 1.0  # Numbers are helpful but shouldn't overpower semantic terms
                
            score += tf_text * weight
            score += tf_heading * weight

        unique_matches = len(set(matched))
        if unique_matches > 1:
            score += unique_matches * 1.5
        return score, matched
