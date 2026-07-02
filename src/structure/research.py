"""Industry research report metric extraction."""

from __future__ import annotations

import re

from src.structure.document_blocks import DocumentBlock, split_document_blocks
from src.structure.schema import SourceSpan, StructuredFact


METRIC_ALIASES: dict[str, tuple[str, ...]] = {
    "银保渠道保费贡献率": ("银保渠道保费贡献率", "银保渠道保费贡献", "银保占比"),
    "复合增速": ("复合增速", "CAGR", "年复合增长率"),
    "市场规模": ("市场规模",),
    "金融信创市场规模": ("金融信创市场规模",),
    "ICT市场规模": ("ICT市场规模", "ICT 市场规模"),
    "光通信市场规模": ("光通信市场规模",),
    "营收同比增长": ("营收同比增长", "收入同比增长", "营收同比"),
    "出货量": ("出货量",),
    "市场份额": ("市场份额",),
}

YEAR_RE = re.compile(r"(20\d{2})\s*年")
VALUE_RE = re.compile(r"(?:达到|达|为|接近|约|预计|同比增长|增长)?\s*(\d+(?:,\d{3})*(?:\.\d+)?)\s*(亿元|亿美元|万亿元|%|百分点|万台|亿颗|万颗)?")


def extract_research_facts(domain: str, doc_id: str, text: str) -> list[StructuredFact]:
    """Extract year-metric-value facts from research report prose."""

    facts: list[StructuredFact] = []
    seen: set[tuple[str, str, str, str]] = set()
    for block in split_document_blocks(domain, doc_id, text):
        compact = _compact(block.text)
        for metric, aliases in METRIC_ALIASES.items():
            alias = _best_alias(compact, aliases)
            if not alias:
                continue
            period = _nearest_year(compact, compact.find(alias))
            value, unit = _value_after_alias(compact, alias)
            if not value:
                continue
            key = (period, metric, value, block.block_id)
            if key in seen:
                continue
            seen.add(key)
            facts.append(
                StructuredFact(
                    domain=domain,
                    doc_id=doc_id,
                    fact_type="research_metric",
                    period=period,
                    metric=metric,
                    value=value.replace(",", ""),
                    unit=unit,
                    normalized_value=_to_float(value),
                    source=_source_span(doc_id, block),
                    metadata={"alias": alias, "heading": block.heading},
                )
            )
    return facts


def _best_alias(text: str, aliases: tuple[str, ...]) -> str:
    for alias in sorted(aliases, key=len, reverse=True):
        if alias.replace(" ", "") in text:
            return alias.replace(" ", "")
    return ""


def _nearest_year(text: str, pos: int) -> str:
    candidates = list(YEAR_RE.finditer(text))
    if not candidates:
        return ""
    match = min(candidates, key=lambda item: abs(item.start() - max(pos, 0)))
    return match.group(1)


def _value_after_alias(text: str, alias: str) -> tuple[str, str]:
    pos = text.find(alias)
    if pos < 0:
        return "", ""
    after = text[pos + len(alias) : pos + len(alias) + 80]
    match = _first_non_year_value(after)
    if match:
        return match.group(1), match.group(2) or ""
    before = text[max(0, pos - 40) : pos]
    before_matches = list(VALUE_RE.finditer(before))
    if before_matches:
        match = before_matches[-1]
        return match.group(1), match.group(2) or ""
    return "", ""


def _first_non_year_value(text: str) -> re.Match[str] | None:
    for match in VALUE_RE.finditer(text):
        value = match.group(1)
        if re.fullmatch(r"20\d{2}", value):
            continue
        return match
    return None


def _compact(text: str) -> str:
    return re.sub(r"\s+", "", text)


def _to_float(value: str) -> float | None:
    try:
        return float(value.replace(",", ""))
    except ValueError:
        return None


def _source_span(doc_id: str, block: DocumentBlock) -> SourceSpan:
    return SourceSpan(doc_id=doc_id, page=block.page, block_id=block.block_id, text=block.text)
