# Dynamic Memory Compression & Multi-Round Reasoning Pipeline

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement the "Dynamic Memory Compression" mechanism required by the AFAC2026 competition to maximize Accuracy while minimizing Token consumption. 

**Architecture:** 
Instead of concatenating all retrieved evidence for all options into a single massive prompt (which causes context bloat and distraction), or running fully independent queries (which loses cross-option context), we will implement a **Multi-Round Memory-Augmented Agent**.

According to state-of-the-art 2026 research (e.g., SimpleMem, Infini Memory), dynamic memory compression for LLMs relies on:
1. **Semantic Structured Compression**: Distilling raw retrieved chunks into dense, task-specific facts.
2. **Recursive Memory Consolidation**: Passing a compressed "Working Memory" from one reasoning step to the next, instead of raw text.

**Implementation Steps:**

### Task 1: Refactor `MemoryState` for Dynamic Compression
**Files:**
- Modify: `src/agent/agent.py`
- Modify: `config/config.yaml`

- [ ] **Step 1: Enhance MemoryState**
Update `MemoryState` to hold `working_memory` (a compressed string or list of key facts).
Add a configuration in `config.yaml` under `agent:`: `use_dynamic_memory: true`, `max_rounds: 4`.

- [ ] **Step 2: Add `compress_evidence` method**
Create a method `compress_evidence_for_option(option_text, raw_evidence)` that uses the LLM (or heuristics if token budget is tight) to distill the raw chunks into 1-2 concise sentences of pure facts. (e.g. "2025 Revenue is 10M", not the whole paragraph). Wait, using LLM for compression uses more tokens. A better way: The LLM outputs the "compressed fact" *along* with its option verdict in the same JSON!

### Task 2: Multi-Round Option Evaluation Loop
**Files:**
- Modify: `src/agent/agent.py`
- Modify: `tests/test_dynamic_memory.py` (New)

- [ ] **Step 1: Sequential Option Processing**
Instead of sending all options and all evidence in one prompt, if `use_dynamic_memory` is true, process options one by one (or in small batches).
For each option:
  1. Retrieve option-specific evidence (already supported by `EvidenceBuilder`).
  2. Prompt the LLM with: `Question`, `Option`, `Option Evidence`, and `Current Working Memory`.
  3. The LLM outputs: `{"verdict": true/false, "extracted_fact": "concise fact found"}`.
  4. Append `extracted_fact` to `Working Memory`.

- [ ] **Step 2: Final Conclusion Round**
After all options are evaluated, if the question is `mcq` (and we found multiple true or no true) or `multi`, we do a final fast pass:
Give the LLM *only* the `Working Memory` (which is highly compressed, ~100 tokens total) and ask for the final answer format.
If we are highly confident during the loop (e.g., found the true option for MCQ), we can short-circuit and save tokens!

### Task 3: Token-Aware Short-Circuiting
**Files:**
- Modify: `src/agent/agent.py`

- [ ] **Step 1: Short-Circuit Logic for MCQ and TF**
For `mcq` (Single Choice) and `tf` (True/False), if round 1 evaluates Option A and the LLM is highly confident it's TRUE, and we extract the fact, we can potentially skip B, C, D! But wait, AFAC options can be tricky. Maybe we just evaluate until we find the definitive answer, then stop. This saves up to 75% of tokens for MCQ.

- [ ] **Step 2: Short-Circuit Logic for Document Reading**
If `structured_facts` already contains the definitive answer, skip raw document retrieval entirely!

### Task 4: Evaluation and Tuning
- [ ] **Step 1: Verification**
Run the modified agent on the `A` split. Compare `total_tokens` with the baseline.
Ensure the JSON output is parsed correctly.
