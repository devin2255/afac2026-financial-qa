# Domain Structured Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a deterministic domain-structured evidence layer that extracts reusable facts from financial reports and regulatory documents before LLM answering.

**Architecture:** The pipeline reads located contest documents through `DocumentRegistry`, splits them into traceable blocks, dispatches domain extractors, and writes JSONL facts with source spans. The answer agent can later retrieve structured facts first and raw text only as fallback.

**Tech Stack:** Python standard library, existing `DocumentRegistry`, `unittest`, JSONL files under `output/structured_facts`.

---

### Task 1: Structured Fact Schema

**Files:**
- Create: `src/structure/__init__.py`
- Create: `src/structure/schema.py`
- Test: `tests/test_structure_schema.py`

- [ ] **Step 1: Write failing tests**

Create tests that verify a fact can be serialized to JSON, written to JSONL, and read back without losing `domain`, `doc_id`, `metric`, `value`, or source text.

Run: `python -m unittest tests.test_structure_schema -v`
Expected: FAIL because `src.structure.schema` does not exist.

- [ ] **Step 2: Implement minimal schema**

Add `SourceSpan`, `StructuredFact`, `facts_to_jsonl()`, `write_jsonl()`, and `read_jsonl()`.

- [ ] **Step 3: Verify**

Run: `python -m unittest tests.test_structure_schema -v`
Expected: PASS.

### Task 2: Traceable Document Blocks

**Files:**
- Create: `src/structure/document_blocks.py`
- Test: `tests/test_document_blocks.py`

- [ ] **Step 1: Write failing tests**

Create tests that verify page markers are preserved, Markdown headings carry into later blocks, and Chinese article headings such as `第十条` become regulatory article blocks.

Run: `python -m unittest tests.test_document_blocks -v`
Expected: FAIL because `split_document_blocks()` does not exist.

- [ ] **Step 2: Implement minimal splitter**

Add `DocumentBlock` and `split_document_blocks(domain, doc_id, text)`. Keep block ids stable as `doc_id:p0001:b0001`.

- [ ] **Step 3: Verify**

Run: `python -m unittest tests.test_document_blocks -v`
Expected: PASS.

### Task 3: Financial Report Metric Facts

**Files:**
- Create: `src/structure/financial_reports.py`
- Test: `tests/test_financial_reports_structure.py`

- [ ] **Step 1: Write failing tests**

Create tests that verify common aliases such as `营业总收入` map to `营业收入`, report year and company are inferred from the document id when possible, and metric facts keep the source span.

Run: `python -m unittest tests.test_financial_reports_structure -v`
Expected: FAIL because `extract_financial_report_facts()` does not exist.

- [ ] **Step 2: Implement metric extraction**

Use deterministic regex and alias tables for common annual-report metrics. Extract the nearest numeric value and unit from the matched block.

- [ ] **Step 3: Verify**

Run: `python -m unittest tests.test_financial_reports_structure -v`
Expected: PASS.

### Task 4: Regulatory Article Facts

**Files:**
- Create: `src/structure/regulatory.py`
- Test: `tests/test_regulatory_structure.py`

- [ ] **Step 1: Write failing tests**

Create tests that verify each `第...条` block becomes a `regulatory_article` fact with `article_no`, heading, and full source text.

Run: `python -m unittest tests.test_regulatory_structure -v`
Expected: FAIL because `extract_regulatory_facts()` does not exist.

- [ ] **Step 2: Implement article extraction**

Use the document block splitter and store article number plus heading in metadata.

- [ ] **Step 3: Verify**

Run: `python -m unittest tests.test_regulatory_structure -v`
Expected: PASS.

### Task 5: Offline Structured Fact Builder

**Files:**
- Create: `src/structure/pipeline.py`
- Create: `scripts/build_structured_facts.py`
- Test: `tests/test_structure_pipeline.py`

- [ ] **Step 1: Write failing tests**

Create tests that verify questions are deduplicated by `(domain, doc_id)`, domain-specific extractors are dispatched, and unsupported domains are skipped without crashing.

Run: `python -m unittest tests.test_structure_pipeline -v`
Expected: FAIL because `build_structured_facts()` does not exist.

- [ ] **Step 2: Implement builder**

Add `build_structured_facts(questions, registry)` and a CLI that writes `all.jsonl` plus one JSONL per domain.

- [ ] **Step 3: Verify**

Run: `python -m unittest tests.test_structure_pipeline -v`
Expected: PASS.

### Task 6: End-To-End Verification

**Files:**
- No additional production files expected.

- [ ] **Step 1: Run all tests**

Run: `python -m unittest discover -s tests -v`
Expected: all tests pass.

- [ ] **Step 2: Build local facts**

Run: `.venv\Scripts\python.exe scripts\build_structured_facts.py --split A --output-dir output\structured_facts`
Expected: JSONL files are created with non-zero facts for `financial_reports` and `regulatory` when source documents are available.
