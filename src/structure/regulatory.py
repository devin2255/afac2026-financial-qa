"""Regulatory article extraction."""

from __future__ import annotations

from src.structure.document_blocks import ARTICLE_RE, split_document_blocks
from src.structure.schema import SourceSpan, StructuredFact


def extract_regulatory_facts(domain: str, doc_id: str, text: str) -> list[StructuredFact]:
    """Extract article-level regulatory facts."""

    facts: list[StructuredFact] = []
    for block in split_document_blocks(domain, doc_id, text):
        if block.kind != "article":
            continue
        article_match = ARTICLE_RE.match(block.text)
        if not article_match:
            continue
        article_no = article_match.group(1)
        facts.append(
            StructuredFact(
                domain=domain,
                doc_id=doc_id,
                fact_type="regulatory_article",
                source=SourceSpan(
                    doc_id=doc_id,
                    page=block.page,
                    block_id=block.block_id,
                    text=block.text,
                ),
                metadata={
                    "article_no": article_no,
                    "heading": block.heading or article_no,
                },
            )
        )
    return facts

