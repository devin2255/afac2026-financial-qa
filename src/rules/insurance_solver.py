"""Deterministic insurance clause solver for exclusion/coverage chapter questions."""

from __future__ import annotations

import re

from src.structure.document_blocks import split_document_blocks


EXCLUSION_MARKERS = (
    "责任免除",
    "除外责任",
    "免责",
    "不承担保险责任",
    "不承担给付",
    "不负责赔偿",
    "我们不承担",
)
COVERAGE_MARKERS = (
    "保险责任",
    "保障范围",
    "给付保险金",
    "承担保险责任",
    "我们承担",
    "应当给付",
)

TERM_RE = re.compile(r"[\u4e00-\u9fff]{3,}")


def solve_insurance_question(question: dict, documents: dict[str, str]) -> str:
    """Return a high-confidence answer for exclusion/coverage questions, else ''."""

    if question.get("domain") != "insurance":
        return ""

    mode = _question_mode(str(question.get("question", "")))
    if mode is None:
        return ""

    options = question.get("options", {})
    doc_ids = [str(doc_id) for doc_id in question.get("doc_ids", [])]
    verdicts: dict[str, bool] = {}

    for letter, option_text in sorted(options.items()):
        verdict = evaluate_insurance_option(str(option_text), question, documents, mode)
        if verdict is None:
            return ""
        verdicts[str(letter)] = verdict

    answer_format = question.get("answer_format", "mcq")
    true_letters = [letter for letter in sorted(verdicts) if verdicts[letter]]

    if answer_format == "multi":
        return "".join(true_letters)
    if answer_format in {"mcq", "tf"} and len(true_letters) == 1:
        return true_letters[0]
    return ""


def evaluate_insurance_option(
    option_text: str,
    question: dict,
    documents: dict[str, str],
    mode: str | None = None,
) -> bool | None:
    mode = mode or _question_mode(str(question.get("question", "")))
    if mode is None:
        return None

    doc_ids = [str(doc_id) for doc_id in question.get("doc_ids", [])]
    target_doc = _target_doc(option_text, doc_ids, documents)
    if not target_doc:
        return None

    doc_text = documents.get(target_doc, "")
    if not doc_text or doc_text.startswith("[文档"):
        return None

    section_kind = _find_scenario_section(doc_text, option_text, question.get("domain", "insurance"), target_doc)
    if section_kind is None:
        return None

    if mode == "exclusion":
        return section_kind == "exclusion"
    if mode == "coverage":
        return section_kind == "coverage"
    return None


def _question_mode(question_text: str) -> str | None:
    if any(keyword in question_text for keyword in ("免责", "除外", "不承担")):
        return "exclusion"
    if any(
        keyword in question_text
        for keyword in ("承担赔偿", "承担保险责任", "保障范围", "需要承担", "可以赔付", "可以赔偿", "应当赔付")
    ):
        return "coverage"
    return None


def _target_doc(option_text: str, doc_ids: list[str], documents: dict[str, str]) -> str:
    product = option_text.split("：", 1)[0].split(":", 1)[0].strip()
    if product:
        for doc_id in doc_ids:
            text = documents.get(doc_id, "")
            if not text:
                continue
            head = text[:800]
            if product in head:
                return doc_id
            for length in range(min(len(product), 10), 3, -1):
                for start in range(len(product) - length + 1):
                    fragment = product[start : start + length]
                    if fragment in head:
                        return doc_id

    if len(doc_ids) == 1:
        return doc_ids[0]
    return ""


def _find_scenario_section(doc_text: str, option_text: str, domain: str, doc_id: str) -> str | None:
    terms = _scenario_terms(option_text)
    if not terms:
        return None

    blocks = split_document_blocks(domain, doc_id, doc_text)
    matched_kinds: list[str] = []

    for block in blocks:
        if not _block_matches_terms(block.text, terms):
            continue
        kind = _block_section_kind(block.heading, block.text)
        if kind != "unknown":
            matched_kinds.append(kind)

    if not matched_kinds:
        return None
    if "exclusion" in matched_kinds:
        return "exclusion"
    if "coverage" in matched_kinds:
        return "coverage"
    return None


def _scenario_terms(option_text: str) -> list[str]:
    scenario = option_text
    if "：" in scenario:
        scenario = scenario.split("：", 1)[1]
    elif ":" in scenario:
        scenario = scenario.split(":", 1)[1]

    terms = TERM_RE.findall(scenario)
    deduped: list[str] = []
    for term in terms:
        if term in {"被保险人", "保险公司", "保险产品", "下列情形", "以下情形"}:
            continue
        if term not in deduped:
            deduped.append(term)
    return deduped


def _block_matches_terms(text: str, terms: list[str]) -> bool:
    compact = re.sub(r"\s+", "", text)
    if not terms:
        return False

    anchor = max(terms, key=len)
    if len(anchor) >= 4:
        trigrams = [anchor[i : i + 3] for i in range(len(anchor) - 2)]
        hits = sum(1 for tri in trigrams if tri in compact)
        if hits >= max(2, int(len(trigrams) * 0.5)):
            return True

    strong = [term for term in terms if len(term) >= 4]
    if strong and any(term in compact for term in strong):
        return True
    weak_hits = sum(1 for term in terms if len(term) >= 3 and term in compact)
    return weak_hits >= 2


def _block_section_kind(heading: str, text: str) -> str:
    haystack = f"{heading}\n{text}"
    if any(marker in haystack for marker in EXCLUSION_MARKERS):
        return "exclusion"
    if any(marker in haystack for marker in COVERAGE_MARKERS):
        return "coverage"
    return "unknown"
