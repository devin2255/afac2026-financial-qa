"""Insurance policy clause extraction."""

from __future__ import annotations

import re

from src.structure.document_blocks import DocumentBlock, split_document_blocks
from src.structure.schema import SourceSpan, StructuredFact


CLAUSE_ALIASES: dict[str, tuple[str, ...]] = {
    "身故保险金": ("身故保险金", "身故给付"),
    "养老保险金": ("养老保险金", "养老年金"),
    "重大疾病保险金": ("重大疾病保险金", "重大疾病"),
    "医疗保险金": ("医疗保险金", "医疗费用保险金", "住院医疗"),
    "等待期": ("等待期",),
    "犹豫期": ("犹豫期",),
    "责任免除": ("责任免除", "免除保险人责任", "免责"),
    "退保": ("退保", "解除合同"),
    "现金价值": ("现金价值", "保单账户价值", "个人账户价值"),
    "免赔额": ("免赔额",),
    "赔付比例": ("赔付比例", "给付比例", "报销比例"),
}

VALUE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(日|天|万元|元|%|岁|年)?")


def extract_insurance_facts(domain: str, doc_id: str, text: str) -> list[StructuredFact]:
    """Extract high-signal insurance clauses as structured facts."""

    facts: list[StructuredFact] = []
    seen: set[tuple[str, str]] = set()
    for block in split_document_blocks(domain, doc_id, text):
        compact = _compact(block.text)
        for metric, aliases in CLAUSE_ALIASES.items():
            alias = _first_alias(compact, aliases)
            if not alias:
                continue
            key = (metric, block.block_id)
            if key in seen:
                continue
            seen.add(key)
            value, unit = _extract_value(compact, alias)
            facts.append(
                StructuredFact(
                    domain=domain,
                    doc_id=doc_id,
                    fact_type="insurance_clause",
                    metric=metric,
                    value=value,
                    unit=unit,
                    normalized_value=_to_float(value),
                    source=_source_span(doc_id, block),
                    metadata={"alias": alias, "heading": block.heading},
                )
            )
    return facts


def _first_alias(text: str, aliases: tuple[str, ...]) -> str:
    for alias in aliases:
        if alias in text:
            return alias
    return ""


def _extract_value(text: str, alias: str) -> tuple[str, str]:
    start = text.find(alias)
    window = text[start : start + 80] if start >= 0 else text[:80]
    match = VALUE_RE.search(window)
    if match:
        return match.group(1), match.group(2) or ""
    return "", ""


def _compact(text: str) -> str:
    return re.sub(r"\s+", "", text)


def _to_float(value: str) -> float | None:
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _source_span(doc_id: str, block: DocumentBlock) -> SourceSpan:
    return SourceSpan(doc_id=doc_id, page=block.page, block_id=block.block_id, text=block.text)

