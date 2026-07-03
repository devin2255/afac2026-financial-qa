"""Option-level evidence assembly for financial QA prompts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from src.retrieval.hybrid import HybridRetriever, chunk_text


DOMAIN_QUERY_HINTS = {
    "insurance": ["保险责任", "责任免除", "现金价值", "等待期", "免赔额", "退保", "身故保险金"],
    "regulatory": ["第", "条", "应当", "不得", "股东会", "特别决议", "披露"],
    "financial_contracts": ["发行人", "发行规模", "评级", "受托管理人", "募集资金", "利率"],
    "financial_reports": ["营业收入", "归母净利润", "归属于上市公司股东的净利润", "经营活动现金流", "研发投入", "分红"],
    "research": ["市场规模", "同比", "增速", "占比", "预测", "2025", "2026"],
}


@dataclass(frozen=True)
class EvidenceItem:
    doc_id: str
    chunk_id: str
    score: float
    text: str
    heading: str
    matched_terms: tuple[str, ...]


@dataclass(frozen=True)
class OptionEvidence:
    option: str
    query: str
    items: tuple[EvidenceItem, ...]


@dataclass(frozen=True)
class EvidencePacket:
    qid: str
    options: Mapping[str, OptionEvidence]

    def unique_items(self) -> list[EvidenceItem]:
        seen: set[str] = set()
        items: list[EvidenceItem] = []
        for option in sorted(self.options):
            for item in self.options[option].items:
                if item.chunk_id in seen:
                    continue
                seen.add(item.chunk_id)
                items.append(item)
        return items

    def max_score(self) -> float:
        scores = [item.score for option in self.options.values() for item in option.items]
        return max(scores) if scores else 0.0

    def to_context(self, documents: Mapping[str, str] = None, max_item_chars: int = 900) -> str:
        lines = [f"题目证据包：{self.qid}"]
        
        if documents:
            lines.append("【各文档开头/标题信息】")
            for doc_id, text in documents.items():
                title_info = text[:200].replace('\n', ' ').strip()
                lines.append(f"文档 {doc_id}: {title_info}")
            lines.append("")

        index_by_chunk = {item.chunk_id: idx + 1 for idx, item in enumerate(self.unique_items())}

        for option in sorted(self.options):
            item_numbers = [str(index_by_chunk[item.chunk_id]) for item in self.options[option].items]
            joined = "、".join(item_numbers) if item_numbers else "无"
            lines.append(f"【选项{option}证据】相关片段: {joined}")

        for idx, item in enumerate(self.unique_items(), start=1):
            heading = f" | {item.heading}" if item.heading else ""
            text = item.text[:max_item_chars]
            lines.append(f"【证据{idx}】{item.chunk_id}{heading}\n{text}")
        return "\n\n".join(lines)


class EvidenceBuilder:
    def __init__(
        self,
        top_k_per_option: int = 3,
        chunk_size: int = 900,
        chunk_overlap: int = 120,
    ) -> None:
        self.top_k_per_option = top_k_per_option
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def build(self, question: dict, documents: Mapping[str, str]) -> EvidencePacket:
        chunks = []
        for doc_id, text in documents.items():
            chunks.extend(
                chunk_text(
                    text,
                    doc_id=str(doc_id),
                    chunk_size=self.chunk_size,
                    overlap=self.chunk_overlap,
                )
            )
        retriever = HybridRetriever(chunks)

        n_docs = max(len(documents), 1)
        top_k = max(n_docs * 5, 20)
        top_k_per_doc = 5

        option_map: dict[str, OptionEvidence] = {}
        for option, option_text in sorted(question.get("options", {}).items()):
            query = self._build_query(question, str(option_text))
            results = retriever.search(query, top_k=top_k, top_k_per_doc=top_k_per_doc)
            items = tuple(
                EvidenceItem(
                    doc_id=result.chunk.doc_id,
                    chunk_id=result.chunk.chunk_id,
                    score=result.score,
                    text=result.chunk.text,
                    heading=result.chunk.heading,
                    matched_terms=result.matched_terms,
                )
                for result in results
            )
            option_map[str(option)] = OptionEvidence(option=str(option), query=query, items=items)

        return EvidencePacket(qid=str(question.get("qid", "")), options=option_map)

    def _build_query(self, question: dict, option_text: str) -> str:
        # 将 "除外" "免除" 等关键字加入 query，强迫检索器关注这些字眼
        base_query = " ".join(
            part
            for part in [
                str(question.get("question", "")),
                option_text,
            ]
            if part
        )
        return f"{base_query} 免除 不承担 责任免除 除外"
