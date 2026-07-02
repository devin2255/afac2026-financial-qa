"""Build domain-structured JSONL facts for contest documents."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.doc_registry import DocumentRegistry
from src.structure.pipeline import build_structured_facts, write_fact_outputs
from src.utils.helpers import load_config


def load_questions(questions_dir: Path, split: str) -> list[dict]:
    questions: list[dict] = []
    for question_file in sorted(questions_dir.glob("*_questions.json")):
        data = json.loads(question_file.read_text(encoding="utf-8"))
        for question in data:
            if question.get("split", "").upper() == split.upper():
                questions.append(question)
    questions.sort(key=lambda item: item.get("qid", ""))
    return questions


def main() -> None:
    parser = argparse.ArgumentParser(description="Build AFAC2026 structured facts")
    parser.add_argument("--split", default="A", help="Question split to build, default A")
    parser.add_argument("--config", default="config/config.yaml", help="Config path")
    parser.add_argument("--output-dir", default="output/structured_facts", help="Output directory")
    args = parser.parse_args()

    config = load_config(args.config)
    data_config = config["data"]
    questions = load_questions(Path(data_config["questions_dir"]), args.split)
    registry = DocumentRegistry(
        raw_dir=data_config.get("raw_dir", "data/raw_dataset/raw"),
        processed_dir=data_config.get("processed_pymupdf4llm_dir", "data/processed_pymupdf4llm"),
    )
    facts = build_structured_facts(questions, registry)
    counts = write_fact_outputs(facts, args.output_dir)
    for name in sorted(counts):
        print(f"{name}: {counts[name]}")


if __name__ == "__main__":
    main()
