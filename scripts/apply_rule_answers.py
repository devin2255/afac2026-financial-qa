"""Apply deterministic rule answers on top of an existing result file."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.make_candidate_submissions import load_question_map
from src.agent.run import generate_csv
from src.data.doc_registry import DocumentRegistry
from src.rules.contract_solver import ContractFactTable, solve_contract_question
from src.rules.insurance_solver import solve_insurance_question
from src.structure.schema import read_jsonl


def load_question_documents(question: dict, config: dict) -> dict[str, str]:
    domain = str(question.get("domain", ""))
    registry = DocumentRegistry(
        raw_dir=config.get("data", {}).get("raw_dir", "data/raw_dataset/raw"),
        processed_dir=config.get("data", {}).get(
            "processed_pymupdf4llm_dir", "data/processed_pymupdf4llm"
        ),
    )
    documents: dict[str, str] = {}
    for doc_id in question.get("doc_ids", []):
        source = registry.find(domain, str(doc_id))
        if source and source.readable:
            documents[str(doc_id)] = registry.read_text(source)
    return documents


def apply_contract_rules(
    results: dict[str, dict],
    questions: dict[str, dict],
    facts: list[dict],
) -> tuple[dict[str, dict], int]:
    table = ContractFactTable.from_rows(facts)
    updated = {qid: dict(row) for qid, row in results.items()}
    confirmed = 0
    for qid, question in questions.items():
        if question.get("domain") != "financial_contracts" or qid not in updated:
            continue
        rule_answer = solve_contract_question(question, table)
        if not rule_answer:
            continue
        llm_answer = updated[qid].get("answer", "")
        if llm_answer != rule_answer:
            continue
        updated[qid]["rule_source"] = "financial_contracts"
        confirmed += 1
    return updated, confirmed


def apply_insurance_rules(
    results: dict[str, dict],
    questions: dict[str, dict],
    config: dict,
    documents_by_qid: dict[str, dict[str, str]] | None = None,
) -> tuple[dict[str, dict], int]:
    updated = {qid: dict(row) for qid, row in results.items()}
    changed = 0
    for qid, question in questions.items():
        if question.get("domain") != "insurance" or qid not in updated:
            continue
        documents = (documents_by_qid or {}).get(qid) or load_question_documents(question, config)
        if not documents:
            continue
        rule_answer = solve_insurance_question(question, documents)
        if not rule_answer:
            continue
        if updated[qid].get("answer") != rule_answer:
            changed += 1
        updated[qid]["answer"] = rule_answer
        updated[qid]["rule_source"] = "insurance"
    return updated, changed


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply deterministic rule answers")
    parser.add_argument("--split", default="A")
    parser.add_argument("--base-results", required=True)
    parser.add_argument("--facts", default="output/structured_facts/all.jsonl")
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-csv", required=True)
    args = parser.parse_args()

    results = json.loads(Path(args.base_results).read_text(encoding="utf-8"))
    questions = load_question_map(args.split)
    facts = read_jsonl(args.facts)
    config = {"data": {"raw_dir": "data/raw_dataset/raw", "processed_pymupdf4llm_dir": "data/processed_pymupdf4llm"}}
    updated, contract_confirmed = apply_contract_rules(results, questions, facts)
    updated, insurance_changed = apply_insurance_rules(updated, questions, config)

    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_json).write_text(json.dumps(updated, ensure_ascii=False, indent=2), encoding="utf-8")
    generate_csv(updated, Path(args.output_csv))
    print(f"contract_rules_confirmed={contract_confirmed}")
    print(f"insurance_rules_changed={insurance_changed}")


if __name__ == "__main__":
    main()
