"""Financial report metric extraction."""

from __future__ import annotations

import re
from typing import Iterable

from src.structure.document_blocks import DocumentBlock, split_document_blocks
from src.structure.schema import SourceSpan, StructuredFact


METRIC_ALIASES: dict[str, tuple[str, ...]] = {
    "营业收入": ("营业收入", "营业总收入", "主营业务收入"),
    "归属于上市公司股东的净利润": ("归属于上市公司股东的净利润", "归母净利润"),
    "经营活动产生的现金流量净额": ("经营活动产生的现金流量净额", "经营现金流量净额", "经营现金流"),
    "研发费用": ("研发费用", "研发投入"),
    "现金分红": ("现金分红", "分红", "股息"),
    "基本每股收益": ("基本每股收益",),
    "总资产": ("总资产",),
    "净资产": ("净资产",),
}

ENTITY_BY_DOC_TOKEN = {
    "byd": "比亚迪",
    "catl": "宁德时代",
    "midea": "美的集团",
    "cscec": "中国建筑",
    "chinamobile": "中国移动",
    "cmb": "招商银行",
    "pingan": "中国平安",
}

VALUE_RE = re.compile(r"([-+]?\d[\d,]*(?:\.\d+)?)\s*(亿元|万元|元|亿|万|%|百分点)?")


def extract_financial_report_facts(domain: str, doc_id: str, text: str) -> list[StructuredFact]:
    """Extract common metric facts from annual report text."""

    entity = infer_entity(doc_id, text)
    period = infer_period(doc_id, text)
    facts: list[StructuredFact] = []
    seen: set[tuple[str, str, str, str]] = set()

    for block in split_document_blocks(domain, doc_id, text):
        block_text = _compact(block.text)
        for metric, aliases in METRIC_ALIASES.items():
            match = _find_alias(block_text, aliases)
            if not match:
                continue
            value, unit = _extract_value_near_alias(block_text, match.end())
            if not value:
                continue
            key = (metric, period, value, block.block_id)
            if key in seen:
                continue
            seen.add(key)
            facts.append(
                StructuredFact(
                    domain=domain,
                    doc_id=doc_id,
                    fact_type="financial_metric",
                    entity=entity,
                    period=period,
                    metric=metric,
                    value=value.replace(",", ""),
                    unit=unit,
                    normalized_value=_to_float(value),
                    source=_source_span(doc_id, block),
                    metadata={"alias": match.group(0), "heading": block.heading},
                )
            )

    return facts


def infer_entity(doc_id: str, text: str = "") -> str:
    lowered = doc_id.lower()
    for token, entity in ENTITY_BY_DOC_TOKEN.items():
        if token in lowered:
            return entity
    for entity in ENTITY_BY_DOC_TOKEN.values():
        if entity in text[:3000]:
            return entity
    return ""


def infer_period(doc_id: str, text: str = "") -> str:
    doc_match = re.search(r"(20\d{2})", doc_id)
    if doc_match:
        return doc_match.group(1)
    text_match = re.search(r"(20\d{2})\s*年", text[:3000])
    return text_match.group(1) if text_match else ""


def _find_alias(text: str, aliases: Iterable[str]) -> re.Match[str] | None:
    for alias in aliases:
        match = re.search(re.escape(alias), text)
        if match:
            return match
    return None


def _extract_value_near_alias(text: str, alias_end: int) -> tuple[str, str]:
    after = text[alias_end : alias_end + 80]
    match = VALUE_RE.search(after)
    if match:
        return match.group(1), match.group(2) or ""

    before = text[max(0, alias_end - 80) : alias_end]
    before_matches = list(VALUE_RE.finditer(before))
    if before_matches:
        match = before_matches[-1]
        return match.group(1), match.group(2) or ""
    return "", ""


def _compact(text: str) -> str:
    return re.sub(r"\s+", "", text)


def _to_float(value: str) -> float | None:
    try:
        return float(value.replace(",", ""))
    except ValueError:
        return None


def _source_span(doc_id: str, block: DocumentBlock) -> SourceSpan:
    return SourceSpan(
        doc_id=doc_id,
        page=block.page,
        block_id=block.block_id,
        text=block.text,
    )

