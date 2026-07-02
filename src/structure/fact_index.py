"""Lightweight retrieval over structured facts."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable


TERM_RE = re.compile(r"20\d{2}|[-+]?\d+(?:\.\d+)?|[A-Za-z]+|[\u4e00-\u9fff]{2,}")
DOMAIN_TERMS = (
    "营业收入",
    "营业总收入",
    "归母净利润",
    "归属于上市公司股东的净利润",
    "经营活动产生的现金流量净额",
    "经营现金流",
    "研发费用",
    "研发投入",
    "现金分红",
    "总资产",
    "净资产",
    "发行人",
    "发行金额",
    "主体信用评级",
    "债项信用评级",
    "受托管理人",
    "主承销商",
    "身故保险金",
    "等待期",
    "责任免除",
    "退保",
    "现金价值",
    "免赔额",
    "赔付比例",
    "市场规模",
    "复合增速",
    "银保渠道保费贡献率",
    "金融信创市场规模",
    "营收同比增长",
    "第十条",
    "第十一条",
)


@dataclass(frozen=True)
class StructuredFactItem:
    domain: str
    doc_id: str
    fact_type: str
    entity: str = ""
    period: str = ""
    metric: str = ""
    value: str = ""
    unit: str = ""
    source_text: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    score: float = 0.0

    def display_text(self, max_source_chars: int = 240) -> str:
        if self.fact_type == "financial_metric":
            headline = f"{self.entity} {self.period} {self.metric} = {self.value}{self.unit}".strip()
        elif self.fact_type == "regulatory_article":
            article_no = self.metadata.get("article_no", "")
            headline = f"{article_no} {self.source_text[:max_source_chars]}".strip()
        else:
            headline = self.source_text[:max_source_chars]
        source = self.source_text[:max_source_chars]
        return f"{headline}\n来源原文：{source}" if source and source not in headline else headline

    @property
    def searchable_text(self) -> str:
        return " ".join(
            str(part)
            for part in [
                self.domain,
                self.doc_id,
                self.fact_type,
                self.entity,
                self.period,
                self.metric,
                self.value,
                self.unit,
                self.source_text,
                " ".join(str(value) for value in self.metadata.values()),
            ]
            if part
        )


class StructuredFactIndex:
    """A deterministic fact index for compact evidence injection."""

    def __init__(self, items: Iterable[StructuredFactItem]) -> None:
        self.items = tuple(items)

    @classmethod
    def from_jsonl(cls, path: Path | str) -> "StructuredFactIndex":
        input_path = Path(path)
        if not input_path.exists():
            return cls(())
        items = []
        for line in input_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            items.append(cls.item_from_row(json.loads(line)))
        return cls(items)

    @staticmethod
    def item_from_row(row: dict[str, Any], score: float = 0.0) -> StructuredFactItem:
        source = row.get("source") or {}
        return StructuredFactItem(
            domain=str(row.get("domain", "")),
            doc_id=str(row.get("doc_id", "")),
            fact_type=str(row.get("fact_type", "")),
            entity=str(row.get("entity", "")),
            period=str(row.get("period", "")),
            metric=str(row.get("metric", "")),
            value=str(row.get("value", "")),
            unit=str(row.get("unit", "")),
            source_text=str(source.get("text", "")),
            metadata=dict(row.get("metadata") or {}),
            score=score,
        )

    def search(self, question: dict, top_k: int = 12) -> list[StructuredFactItem]:
        domain = str(question.get("domain", ""))
        doc_ids = {str(doc_id) for doc_id in question.get("doc_ids", [])}
        question_terms = _extract_terms(str(question.get("question", "")))
        option_terms = _extract_terms(" ".join(str(value) for value in question.get("options", {}).values()))

        scored: list[StructuredFactItem] = []
        for item in self.items:
            if domain and item.domain != domain:
                continue
            if doc_ids and item.doc_id not in doc_ids:
                continue
            score = _score_item(item, question_terms, weight=2.0)
            score += _score_item(item, option_terms, weight=1.0)
            if score <= 0:
                continue
            scored.append(
                StructuredFactItem(
                    domain=item.domain,
                    doc_id=item.doc_id,
                    fact_type=item.fact_type,
                    entity=item.entity,
                    period=item.period,
                    metric=item.metric,
                    value=item.value,
                    unit=item.unit,
                    source_text=item.source_text,
                    metadata=item.metadata,
                    score=score,
                )
            )

        scored.sort(key=lambda item: (-item.score, item.doc_id, item.metric, item.value))
        return scored[:top_k]


def _extract_terms(text: str) -> set[str]:
    terms: set[str] = set()
    for domain_term in DOMAIN_TERMS:
        if domain_term in text:
            terms.add(domain_term)
    
    # Match numbers, English words
    for match in re.finditer(r"20\d{2}|[-+]?\d+(?:\.\d+)?|[A-Za-z]+", text):
        term = match.group(0).strip()
        if len(term) >= 2:
            terms.add(term)
            
    # Extract 2-grams and 3-grams from Chinese blocks
    for match in re.finditer(r"[\u4e00-\u9fff]{2,}", text):
        chunk = match.group(0)
        if len(chunk) <= 4:
            terms.add(chunk)
        for i in range(len(chunk) - 1):
            terms.add(chunk[i:i+2])
        for i in range(len(chunk) - 2):
            terms.add(chunk[i:i+3])
            
    return terms


def _score_item(item: StructuredFactItem, terms: set[str], weight: float = 1.0) -> float:
    text = item.searchable_text
    score = 0.0
    for term in terms:
        if term in text:
            score += 1.0 * weight
        if term and (term == item.metric or term == item.value or term == item.period):
            score += 2.0 * weight
    if item.metric and item.metric in text and item.metric in terms:
        score += 2.0 * weight
    if item.metadata.get("article_no") and str(item.metadata["article_no"]) in terms:
        score += 2.0 * weight
    return score
