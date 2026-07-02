"""Deterministic solver for financial contract issue-term questions."""

from __future__ import annotations

import re
from dataclasses import dataclass, field


COMPANY_RE = re.compile(r"([\u4e00-\u9fffA-Za-z0-9（）()]{2,}(?:证券股份有限公司|控股集团有限公司|集团有限公司|股份有限公司|有限公司|公司))")
FC_TEXT_RE = re.compile(r"fc_text_(\d+)")
AMOUNT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*亿元")
RATING_RE = re.compile(r"(AAA|AA\+|AA|A\+|A)\s*级?")


@dataclass
class ContractFactTable:
    values: dict[str, dict[str, list[str]]] = field(default_factory=dict)

    @classmethod
    def from_rows(cls, rows: list[dict]) -> "ContractFactTable":
        table = cls()
        for row in rows:
            if row.get("domain") != "financial_contracts":
                continue
            doc_id = str(row.get("doc_id", ""))
            metric = str(row.get("metric", ""))
            value = _clean_value(str(row.get("value", "")))
            if not doc_id or not metric or not value or value == "指":
                continue
            table.values.setdefault(doc_id, {}).setdefault(metric, [])
            if value not in table.values[doc_id][metric]:
                table.values[doc_id][metric].append(value)
        return table

    def metric_values(self, doc_id: str, metric: str) -> list[str]:
        return self.values.get(doc_id, {}).get(metric, [])

    def any_value_contains(self, doc_id: str, metric: str, expected: str) -> bool | None:
        values = self.metric_values(doc_id, metric)
        if not values:
            return None
        expected_clean = _compact(expected)
        return any(expected_clean in _compact(value) for value in values)

    def amount(self, doc_id: str) -> float | None:
        values = self.metric_values(doc_id, "发行金额")
        numbers: list[float] = []
        for value in values:
            for match in AMOUNT_RE.finditer(value):
                numbers.append(float(match.group(1)))
        return max(numbers) if numbers else None

    def rating_values(self, doc_id: str) -> list[str]:
        values = []
        for metric in ("主体信用评级", "债项信用评级"):
            values.extend(self.metric_values(doc_id, metric))
        return values


def solve_contract_question(question: dict, table: ContractFactTable) -> str:
    """Return a high-confidence answer, or empty string when not fully solved."""

    if question.get("domain") != "financial_contracts":
        return ""
    options = question.get("options", {})
    # Remove early return. If one option is unresolvable, try to resolve the rest.
    # Return "" only if NO options were resolved AND we can't form a valid answer.
    verdicts: dict[str, bool] = {}
    for letter, option_text in sorted(options.items()):
        verdict = evaluate_contract_option(str(option_text), question, table)
        if verdict is not None:
            verdicts[str(letter)] = verdict

    answer_format = question.get("answer_format", "mcq")
    
    # If it's a multi question, return what we have as long as it's not empty, 
    # but only if we evaluated all options or the evaluated ones are enough.
    # Actually, for safety, if we couldn't evaluate all options, let the LLM handle it.
    if len(verdicts) < len(options):
        return ""
        
    true_letters = [letter for letter in sorted(verdicts) if verdicts[letter]]
    if answer_format == "multi":
        return "".join(true_letters) if true_letters else ""
    if answer_format in {"mcq", "tf"} and len(true_letters) == 1:
        return true_letters[0]
    return ""


def evaluate_contract_option(option_text: str, question: dict, table: ContractFactTable) -> bool | None:
    doc_ids = [str(doc_id) for doc_id in question.get("doc_ids", [])]
    target_docs = _target_docs(option_text, doc_ids)
    if not target_docs:
        return None

    if "发行金额" in option_text or "发行规模" in option_text:
        comparison = _evaluate_amount_option(option_text, target_docs, doc_ids, table)
        if comparison is not None:
            return comparison

    if "证券公司" in option_text:
        return _evaluate_securities_company_option(option_text, target_docs, table)

    if "发行人" in option_text or "发行主体" in option_text:
        issuer_result = _evaluate_issuer_option(option_text, target_docs, table)
        if issuer_result is not None:
            return issuer_result

    if "主体信用评级" in option_text or "主体评级" in option_text:
        rating_result = _evaluate_subject_rating_option(option_text, target_docs, table)
        if rating_result is not None:
            return rating_result

    if "债项信用评级" in option_text:
        bond_rating_result = _evaluate_bond_rating_option(option_text, target_docs, table)
        if bond_rating_result is not None:
            return bond_rating_result

    if "受托管理人" in option_text:
        trustee_result = _evaluate_trustee_option(option_text, target_docs, table)
        if trustee_result is not None:
            return trustee_result

    return None


def _target_docs(option_text: str, doc_ids: list[str]) -> list[str]:
    explicit = [f"text{int(match.group(1)):02d}" for match in FC_TEXT_RE.finditer(option_text)]
    if explicit:
        return [doc_id for doc_id in explicit if doc_id in doc_ids]
    if "两份" in option_text or "均" in option_text:
        return doc_ids
    if "第二份" in option_text and len(doc_ids) > 1:
        return [doc_ids[1]]
    if "第一份" in option_text and doc_ids:
        return [doc_ids[0]]
    if len(doc_ids) == 1:
        return doc_ids
    return []


def _evaluate_issuer_option(option_text: str, target_docs: list[str], table: ContractFactTable) -> bool | None:
    companies = _company_names(option_text)
    if not companies:
        if "证券公司" in option_text:
            return _evaluate_securities_company_option(option_text, target_docs, table)
        return None
    expected = companies[-1]
    results = [table.any_value_contains(doc_id, "发行人", expected) for doc_id in target_docs]
    if any(result is None for result in results):
        return None
    return all(bool(result) for result in results)


def _evaluate_subject_rating_option(option_text: str, target_docs: list[str], table: ContractFactTable) -> bool | None:
    rating_match = RATING_RE.search(option_text)
    if not rating_match:
        return None
    expected = rating_match.group(1)
    results = []
    for doc_id in target_docs:
        values = table.rating_values(doc_id)
        if not values:
            return None
        results.append(any(_subject_rating(value) == expected for value in values))
    return all(results)


def _evaluate_bond_rating_option(option_text: str, target_docs: list[str], table: ContractFactTable) -> bool | None:
    if "负值" in option_text or "为负" in option_text:
        results = []
        for doc_id in target_docs:
            values = table.rating_values(doc_id)
            if not values:
                return None
            results.append(any("/-" in value or value.strip() == "-" for value in values))
        return all(results)
    return None


def _evaluate_amount_option(
    option_text: str,
    target_docs: list[str],
    doc_ids: list[str],
    table: ContractFactTable,
) -> bool | None:
    if ("低于" in option_text or "高于" in option_text) and len(target_docs) == 1 and len(doc_ids) >= 2:
        left = table.amount(target_docs[0])
        right_doc = doc_ids[0] if "第一份" in option_text else doc_ids[1]
        right = table.amount(right_doc)
        if left is None or right is None:
            return None
        return left < right if "低于" in option_text else left > right

    amount_match = AMOUNT_RE.search(option_text)
    if amount_match and len(target_docs) == 1:
        expected = float(amount_match.group(1))
        actual = table.amount(target_docs[0])
        if actual is None:
            return None
        return abs(actual - expected) < 1e-9

    if "设定了上限" in option_text:
        results = []
        for doc_id in target_docs:
            values = table.metric_values(doc_id, "发行金额")
            if not values:
                return None
            results.append(any("不超过" in value or "上限" in value for value in values))
        return all(results)

    return None


def _evaluate_trustee_option(option_text: str, target_docs: list[str], table: ContractFactTable) -> bool | None:
    companies = _company_names(option_text)
    if not companies or len(target_docs) != 1:
        return None
    expected = companies[-1]
    return table.any_value_contains(target_docs[0], "受托管理人", expected)


def _evaluate_securities_company_option(option_text: str, target_docs: list[str], table: ContractFactTable) -> bool | None:
    results = []
    for doc_id in target_docs:
        issuers = table.metric_values(doc_id, "发行人")
        if not issuers:
            return None
        results.append(any("证券" in issuer for issuer in issuers))
    return all(results)


def _subject_rating(value: str) -> str:
    compact = _compact(value)
    if "/" in compact:
        compact = compact.split("/", 1)[0]
    match = RATING_RE.search(compact)
    return match.group(1) if match else ""


def _clean_value(value: str) -> str:
    return re.sub(r"\s+", "", value).strip("。；;，,")


def _compact(text: str) -> str:
    return re.sub(r"\s+", "", text).strip("。；;，,")


def _company_names(text: str) -> list[str]:
    named = re.findall(r"(?:为|是|指定)([\u4e00-\u9fffA-Za-z0-9（）()]{1,}?(?:证券股份有限公司|控股集团有限公司|集团有限公司|股份有限公司|有限公司|公司))", text)
    if named:
        return named
    return COMPANY_RE.findall(text)
