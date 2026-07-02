# Financial QA RAG Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace blind document truncation with a testable local pipeline for document registration, hybrid retrieval, option-level evidence aggregation, and constrained answer prompting.

**Architecture:** The pipeline keeps preprocessing, retrieval, evidence assembly, and LLM prompting as separate units. Local code locates and filters evidence first; Qwen only receives compact option-level evidence packets and returns constrained answer letters.

**Tech Stack:** Python standard library, existing OpenAI-compatible Qwen client, `unittest` for tests, optional `pymupdf4llm` for preprocessing.

---

### Task 1: Document Registry And Preprocess Path Mapping

**Files:**
- Create: `src/data/__init__.py`
- Create: `src/data/doc_registry.py`
- Modify: `src/preprocess/pdf_to_md.py`
- Test: `tests/test_doc_registry.py`

- [ ] **Step 1: Write failing tests**

Create tests that verify:
- regulatory attachment PDFs map to domain `regulatory`, not `attachments`
- raw TXT/HTML/PDF files can be located by `doc_id`
- processed Markdown pages are read in page order
- question coverage reports missing and unreadable documents separately

Run: `python -m unittest tests.test_doc_registry -v`
Expected: FAIL because `src.data.doc_registry` does not exist.

- [ ] **Step 2: Implement document registry**

Add `DocumentSource`, `DocumentRegistry.find()`, `read_text()`, and `check_question_coverage()`. Keep PDF text extraction out of the registry; raw PDF is locatable but unreadable until preprocessing creates Markdown pages.

- [ ] **Step 3: Fix PDF domain inference**

Add an `infer_domain_and_doc_id(pdf_path)` helper so `raw/regulatory/attachments/csrc_0023_att1.pdf` writes to `processed_pymupdf4llm/regulatory/csrc_0023_att1/`.

- [ ] **Step 4: Run tests**

Run: `python -m unittest tests.test_doc_registry -v`
Expected: all tests pass.

### Task 2: Hybrid Local Retrieval

**Files:**
- Create: `src/retrieval/__init__.py`
- Create: `src/retrieval/hybrid.py`
- Test: `tests/test_hybrid_retrieval.py`

- [ ] **Step 1: Write failing tests**

Create tests that verify:
- exact numeric/year matches boost relevant chunks
- heading matches boost section chunks
- query terms from options can retrieve a later chunk instead of the first chunk

Run: `python -m unittest tests.test_hybrid_retrieval -v`
Expected: FAIL because `src.retrieval.hybrid` does not exist.

- [ ] **Step 2: Implement chunking and scoring**

Add `chunk_text()`, `extract_query_terms()`, and `HybridRetriever.search()`. Use deterministic scoring with term hits, numeric hits, and heading hits; no external model dependency.

- [ ] **Step 3: Run tests**

Run: `python -m unittest tests.test_hybrid_retrieval -v`
Expected: all tests pass.

### Task 3: Option-Level Evidence Builder

**Files:**
- Create: `src/agent/evidence.py`
- Test: `tests/test_evidence_builder.py`

- [ ] **Step 1: Write failing tests**

Create tests that verify:
- each A/B/C/D option gets its own query
- evidence preserves `doc_id`, `chunk_id`, `score`, and text
- repeated chunks across options are deduplicated in the final context

Run: `python -m unittest tests.test_evidence_builder -v`
Expected: FAIL because `src.agent.evidence` does not exist.

- [ ] **Step 2: Implement evidence packets**

Add `OptionEvidence`, `EvidencePacket`, and `EvidenceBuilder.build()`. Query text should combine question text, option text, and domain-specific keywords from a small in-code profile.

- [ ] **Step 3: Run tests**

Run: `python -m unittest tests.test_evidence_builder -v`
Expected: all tests pass.

### Task 4: Agent Prompt Integration And Answer Constraints

**Files:**
- Modify: `src/agent/agent.py`
- Modify: `config/config.yaml`
- Test: `tests/test_agent_prompting.py`

- [ ] **Step 1: Write failing tests**

Create tests that verify:
- prompt contains compact option-level evidence instead of first 4000 characters
- `answer_format` is always used for mcq/multi/tf constraints
- multi answers are sorted and deduplicated

Run: `python -m unittest tests.test_agent_prompting -v`
Expected: FAIL against current blind truncation behavior.

- [ ] **Step 2: Add retrieval-backed prompt builder**

Keep the old truncation path behind `agent.use_retrieval: false`. Default to retrieval-backed evidence prompts with a compact JSON output contract.

- [ ] **Step 3: Run tests**

Run: `python -m unittest tests.test_agent_prompting -v`
Expected: all tests pass.

### Task 5: Verification

**Files:**
- No production file changes expected.

- [ ] **Step 1: Run all unit tests**

Run: `python -m unittest discover -s tests -v`
Expected: all tests pass.

- [ ] **Step 2: Run static smoke checks**

Run: `python -m src.preprocess.pdf_to_md --input-dir data/raw_dataset/raw --output-dir data/processed_pymupdf4llm --workers 1 --json output/preprocess_smoke.json`
Expected: command starts converting PDFs and maps regulatory attachments under `regulatory`; stop manually if full conversion is too slow.

- [ ] **Step 3: Run a limited agent dry run only when API key is available**

Run: `python -m src.agent.run --split A --limit 1 --workers 1`
Expected: one answered question and valid `output/submission_a.csv` with summary token row.
