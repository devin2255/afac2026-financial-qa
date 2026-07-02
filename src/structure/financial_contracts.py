"""Financial contract and bond prospectus term extraction."""

from __future__ import annotations

import re

from src.structure.document_blocks import DocumentBlock, split_document_blocks
from src.structure.schema import SourceSpan, StructuredFact


TERM_ALIASES: dict[str, tuple[str, ...]] = {
    "发行人": ("发行人", "发行主体", "公司名称"),
    "发行金额": ("本期债券发行金额", "发行金额", "募集资金总额", "注册金额", "发行规模"),
    "主体信用评级": ("主体信用评级", "主体评级", "信用评级结果"),
    "债项信用评级": ("债项信用评级", "债券信用评级"),
    "受托管理人": ("受托管理人",),
    "主承销商": ("主承销商", "牵头主承销商", "联席主承销商"),
    "簿记管理人": ("簿记管理人",),
    "增信情况": ("增信情况", "担保情况", "担保人"),
    "募集资金用途": ("募集资金用途", "资金用途"),
    "期限": ("债券期限", "发行期限", "期限"),
    "票面利率": ("票面利率", "利率"),
}

INLINE_KEYS = (
    "发行人",
    "发行主体",
    "牵头主承销商",
    "联席主承销商",
    "主承销商",
    "簿记管理人",
    "受托管理人",
    "发行金额",
    "本期债券发行金额",
    "注册金额",
    "募集资金总额",
    "增信措施情况",
    "增信情况",
    "信用评级结果",
    "主体信用评级",
    "主体评级",
    "债项信用评级",
    "信用评级机构",
)
INLINE_KEY_RE = re.compile("|".join(re.escape(key) + r"\s*[：:]" for key in sorted(INLINE_KEYS, key=len, reverse=True)))


def extract_financial_contract_facts(domain: str, doc_id: str, text: str) -> list[StructuredFact]:
    """Extract compact contract terms from tables and key-value lines."""

    facts: list[StructuredFact] = []
    seen: set[tuple[str, str, str]] = set()
    for block in split_document_blocks(domain, doc_id, text):
        for key_text, value in _iter_key_values(block.text):
            metric = _canonical_metric(key_text)
            if not metric or not value:
                continue
            fact_key = (metric, value, block.block_id)
            if fact_key in seen:
                continue
            seen.add(fact_key)
            facts.append(
                StructuredFact(
                    domain=domain,
                    doc_id=doc_id,
                    fact_type="contract_term",
                    metric=metric,
                    value=value,
                    source=_source_span(doc_id, block),
                    metadata={"raw_key": key_text, "heading": block.heading},
                )
            )
    return facts


def _iter_key_values(text: str):
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or re.fullmatch(r"\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?", stripped):
            continue
        if stripped.startswith("|") and stripped.endswith("|"):
            cells = [cell.strip().strip("*") for cell in stripped.strip("|").split("|")]
            if len(cells) >= 2:
                yield cells[0], cells[1]
                continue
        inline_pairs = list(_iter_inline_key_values(stripped))
        if len(inline_pairs) > 1:
            yield from inline_pairs
            continue
        match = re.match(r"([^：:]{2,24})[：:]\s*(.+)", stripped)
        if match:
            yield match.group(1).strip(), match.group(2).strip()


def _iter_inline_key_values(line: str):
    matches = list(INLINE_KEY_RE.finditer(line))
    for index, match in enumerate(matches):
        key = match.group(0).rstrip("：:").strip()
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(line)
        value = line[start:end].strip()
        if value:
            yield key, _clean_value(value)


def _canonical_metric(key_text: str) -> str:
    compact = re.sub(r"\s+", "", key_text).replace("**", "")
    for metric, aliases in TERM_ALIASES.items():
        if any(alias in compact for alias in aliases):
            return metric
    return ""


def _clean_value(value: str) -> str:
    return re.sub(r"\s+", "", value.replace("**", "")).strip("。；;，,")


def _source_span(doc_id: str, block: DocumentBlock) -> SourceSpan:
    return SourceSpan(doc_id=doc_id, page=block.page, block_id=block.block_id, text=block.text)
