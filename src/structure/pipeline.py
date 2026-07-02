"""Build structured facts from contest questions and documents."""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Protocol

from src.structure.financial_reports import extract_financial_report_facts
from src.structure.financial_contracts import extract_financial_contract_facts
from src.structure.insurance import extract_insurance_facts
from src.structure.regulatory import extract_regulatory_facts
from src.structure.research import extract_research_facts
from src.structure.schema import StructuredFact, write_jsonl


class RegistryLike(Protocol):
    def read_document(self, domain: str, doc_id: str) -> str:
        ...


EXTRACTORS = {
    "insurance": extract_insurance_facts,
    "financial_contracts": extract_financial_contract_facts,
    "financial_reports": extract_financial_report_facts,
    "regulatory": extract_regulatory_facts,
    "research": extract_research_facts,
}


def build_structured_facts(questions: Iterable[dict], registry) -> list[StructuredFact]:
    """Build facts for all supported `(domain, doc_id)` references in questions."""

    doc_refs = _collect_supported_doc_refs(questions)
    facts: list[StructuredFact] = []
    for domain, doc_id in doc_refs:
        text = _read_document(registry, domain, doc_id)
        if not text:
            continue
        extractor = EXTRACTORS[domain]
        facts.extend(extractor(domain, doc_id, text))
    return facts


def group_facts_by_domain(facts: Iterable[StructuredFact]) -> dict[str, list[StructuredFact]]:
    grouped: dict[str, list[StructuredFact]] = defaultdict(list)
    for fact in facts:
        grouped[fact.domain].append(fact)
    return dict(grouped)


def write_fact_outputs(facts: Iterable[StructuredFact], output_dir) -> dict[str, int]:
    from pathlib import Path

    output_path = Path(output_dir)
    fact_list = list(facts)
    write_jsonl(fact_list, output_path / "all.jsonl")

    counts = {"all": len(fact_list)}
    for domain, domain_facts in group_facts_by_domain(fact_list).items():
        write_jsonl(domain_facts, output_path / f"{domain}.jsonl")
        counts[domain] = len(domain_facts)
    return counts


def _collect_supported_doc_refs(questions: Iterable[dict]) -> list[tuple[str, str]]:
    seen: set[tuple[str, str]] = set()
    refs: list[tuple[str, str]] = []
    for question in questions:
        domain = str(question.get("domain", ""))
        if domain not in EXTRACTORS:
            continue
        for doc_id_value in question.get("doc_ids", []):
            ref = (domain, str(doc_id_value))
            if ref in seen:
                continue
            seen.add(ref)
            refs.append(ref)
    return refs


def _read_document(registry, domain: str, doc_id: str) -> str:
    if hasattr(registry, "read_document"):
        return registry.read_document(domain, doc_id)

    source = registry.find(domain, doc_id)
    if source is None:
        return ""
    return registry.read_text(source)
