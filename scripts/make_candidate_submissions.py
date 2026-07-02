"""Create candidate submission CSVs by mixing two prior result files."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Callable, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agent.run import generate_csv, load_questions
from src.utils.helpers import load_config


Selector = Callable[[dict, dict, dict], bool]


def load_results(path: Path | str) -> dict[str, dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_question_map(split: str) -> dict[str, dict]:
    config = load_config()
    questions = load_questions(Path(config["data"]["questions_dir"]), split)
    return {question["qid"]: question for question in questions}


def build_candidate(
    base: dict[str, dict],
    challenger: dict[str, dict],
    questions: dict[str, dict],
    selector: Selector,
) -> dict[str, dict]:
    """Use challenger answer only for selected questions."""

    results: dict[str, dict] = {}
    for qid in sorted(base):
        row = dict(base[qid])
        challenger_row = challenger.get(qid, {})
        question = questions.get(qid, {})
        if challenger_row and selector(question, row, challenger_row):
            row.update(
                {
                    "answer": challenger_row.get("answer", row.get("answer", "")),
                    "prompt_tokens": challenger_row.get("prompt_tokens", row.get("prompt_tokens", 0)),
                    "completion_tokens": challenger_row.get("completion_tokens", row.get("completion_tokens", 0)),
                    "total_tokens": challenger_row.get("total_tokens", row.get("total_tokens", 0)),
                    "candidate_source": "challenger",
                }
            )
        else:
            row["candidate_source"] = "base"
        results[qid] = row
    return results


def domain_selector(domains: Iterable[str]) -> Selector:
    domain_set = set(domains)
    return lambda question, _base, _challenger: question.get("domain") in domain_set


def multi_selector() -> Selector:
    return lambda question, _base, _challenger: question.get("answer_format") == "multi"


def non_multi_selector() -> Selector:
    return lambda question, _base, _challenger: question.get("answer_format") != "multi"


def answer_length_selector(lengths: Iterable[int]) -> Selector:
    length_set = set(lengths)
    return lambda _question, _base, challenger: len(str(challenger.get("answer", ""))) in length_set


def and_selector(*selectors: Selector) -> Selector:
    return lambda question, base, challenger: all(selector(question, base, challenger) for selector in selectors)


def not_selector(selector: Selector) -> Selector:
    return lambda question, base, challenger: not selector(question, base, challenger)


def count_changed_answers(base: dict[str, dict], candidate: dict[str, dict]) -> int:
    return sum(
        1
        for qid, row in candidate.items()
        if str(row.get("answer", "")) != str(base.get(qid, {}).get("answer", ""))
    )


def write_answer_diff(
    path: Path | str,
    base: dict[str, dict],
    challenger: dict[str, dict],
    questions: dict[str, dict],
) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["qid", "domain", "answer_format", "base", "challenger"])
        for qid in sorted(base):
            base_answer = str(base[qid].get("answer", ""))
            challenger_answer = str(challenger.get(qid, {}).get("answer", ""))
            if base_answer == challenger_answer:
                continue
            question = questions.get(qid, {})
            writer.writerow(
                [
                    qid,
                    question.get("domain", ""),
                    question.get("answer_format", ""),
                    base_answer,
                    challenger_answer,
                ]
            )


def candidate_selectors() -> dict[str, Selector]:
    domains = {
        "fc": "financial_contracts",
        "fin": "financial_reports",
        "ins": "insurance",
        "reg": "regulatory",
        "res": "research",
    }
    selectors: dict[str, Selector] = {}
    for short, domain in domains.items():
        selectors[f"take_{short}"] = domain_selector({domain})
        selectors[f"take_{short}_multi"] = and_selector(domain_selector({domain}), multi_selector())
        selectors[f"take_{short}_non_multi"] = and_selector(domain_selector({domain}), non_multi_selector())

    selectors.update(
        {
            "take_multi": multi_selector(),
            "take_non_multi": non_multi_selector(),
            "take_single_letter": answer_length_selector({1}),
            "take_not_abcd": lambda _q, _b, c: str(c.get("answer", "")) != "ABCD",
            "take_multi_not_abcd": and_selector(multi_selector(), lambda _q, _b, c: str(c.get("answer", "")) != "ABCD"),
            "take_fin_reg": domain_selector({"financial_reports", "regulatory"}),
            "take_fc_ins_res": domain_selector({"financial_contracts", "insurance", "research"}),
        }
    )
    return selectors


def main() -> None:
    parser = argparse.ArgumentParser(description="Create mixed candidate submissions")
    parser.add_argument("--split", default="A")
    parser.add_argument("--base", required=True)
    parser.add_argument("--challenger", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--prefix", default="candidate")
    args = parser.parse_args()

    base = load_results(args.base)
    challenger = load_results(args.challenger)
    questions = load_question_map(args.split)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    write_answer_diff(output_dir / f"{args.prefix}_answer_diff.csv", base, challenger, questions)
    for name, selector in candidate_selectors().items():
        candidate = build_candidate(base, challenger, questions, selector)
        generate_csv(candidate, output_dir / f"{args.prefix}_{name}.csv")
        print(f"{args.prefix}_{name}: changed={count_changed_answers(base, candidate)}")


if __name__ == "__main__":
    main()
