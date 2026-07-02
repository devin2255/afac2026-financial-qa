"""Shared schema for structured evidence facts."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class SourceSpan:
    """Trace back a structured fact to the source document block."""

    doc_id: str
    page: int | None = None
    block_id: str = ""
    text: str = ""


@dataclass(frozen=True)
class StructuredFact:
    """A normalized, source-backed fact extracted from a contest document."""

    domain: str
    doc_id: str
    fact_type: str
    entity: str = ""
    period: str = ""
    metric: str = ""
    value: str = ""
    unit: str = ""
    normalized_value: float | None = None
    source: SourceSpan = field(default_factory=lambda: SourceSpan(doc_id=""))
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def facts_to_jsonl(facts: Iterable[StructuredFact]) -> str:
    """Serialize facts to newline-delimited JSON."""

    lines = [
        json.dumps(fact.to_json(), ensure_ascii=False, sort_keys=True)
        for fact in facts
    ]
    return "\n".join(lines) + ("\n" if lines else "")


def write_jsonl(facts: Iterable[StructuredFact], path: Path | str) -> None:
    """Write structured facts to JSONL."""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(facts_to_jsonl(facts), encoding="utf-8")


def read_jsonl(path: Path | str) -> list[dict[str, Any]]:
    """Read JSONL rows as dictionaries."""

    input_path = Path(path)
    rows: list[dict[str, Any]] = []
    if not input_path.exists():
        return rows
    for line in input_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows

