# SkillAudit AI — Architecture & Design

## 1. System Overview
SkillAudit AI is a lightweight, explainable, human-in-the-loop skill-tag evaluation platform. It serves two independent goals:
1. **Original Model Audit:** Measure precision, recall, miss rate, F1, and failure modes of an existing skill-tagging model against human ground truth and an approved canonical vocabulary.
2. **Multi-Agent AI Evaluation:** Measure how accurately a LangGraph multi-agent RAG pipeline (`Skill Extraction Agent` → `Verification Agent` → bounded reconciliation) reproduces human skill classification independently without anchoring on original model tags or human labels.

## 2. Dataset Findings (Phase 0 Inspection)
- **`data/skill-list.csv`**: 54 canonical skills (`skill` column), ASCII/UTF-8, sorted alphabetically, no duplicates.
- **`data/job-descriptions-tagged.csv`**: 50 synthetic JDs (`jd_id`, `title`, `company`, `description`, `model_tags`), semicolon-delimited tags.
- **Observed Normalization & Policy Cases in `model_tags`:**
  - Exact canonical matches (`Python`, `SQL`, `Docker`, `Figma`, etc.).
  - Unambiguous aliases/abbreviations: `JS` → `JavaScript`, `Node` → `Node.js`, `ML` → `Machine Learning`, `Excel` → `Microsoft Excel`, `Postgres` → `PostgreSQL`.
  - Spelling variations: `Financial Modeling` → `Financial Modelling`.
  - Ambiguous / non-equivalent tags: `API` (not automatically mapped to `REST APIs` per policy), `Social Media` (ambiguous shorthand vs `Social Media Marketing`).
  - Out-of-vocabulary (OOV) soft-skill tags: `Teamwork`, `Leadership`, `Time Management`, `Problem Solving`, `Communication`.
  - Apparent company-name hallucinations in original model tags: `SAP` (Orbit Logistics), `Kubernetes` (Lumen Cloud Systems), `Machine Learning` (Nimbus AI Labs), `Blockchain` (Kosha Fintech).
  - Required vs Preferred patterns in descriptions: `"We need someone who knows..."`, `"You will use ... every day"`, `"You must be comfortable with..."`, `"Required: ..."` vs `"is a plus, not a must"`, `"Bonus if you have used ..."`, `"Nice to have: ..."`.

## 3. Core Architectural Principles
1. **Strict Evaluation Isolation:**
   - AI Extraction and Verification agents never receive `model_tags` or human labels.
   - Human evaluators never see AI classification decisions until human evaluation is submitted and locked.
   - AI results and human results are stored in separate repository tables keyed by `(dataset_hash, policy_version, run_id/version)`.
2. **Deterministic Classification & Metrics (`evaluation/`):**
   - Given canonical universe $U$, normalized predictions $P$ (preserving distinct OOV raw tags), and relevant set $R$ ($H$ for human, $A$ for AI):
     - $TP = P \cap R$, $FP = P - R$, $FN = R - P$, $TN = U - (P \cup R)$.
   - Agent performance vs Human is computed separately: $Agent\_TP = A \cap H$, $Agent\_FP = A - H$, $Agent\_FN = H - A$, $Agent\_TN = U - (A \cup H)$.
   - Micro-averaged global Precision, Recall, Miss Rate, F1, Accuracy, Required/Preferred Recall, Exact JD Match, and 4-class Confusion Matrix (`TP, FP, FN, TN` order) with impossible-transition invariant checks (`TP↔FN` and `FP↔TN` are impossible under shared $P$).
3. **Hybrid RAG Grounding (`rag/`):**
   - Combines: (1) Exact keyword match, (2) Synonym/alias match, (3) FAISS + `all-MiniLM-L6-v2` semantic retrieval (persisted locally and keyed by KB hash), and (4) Full canonical vocabulary fallback so small vocabularies never suffer recall loss from retrieval cutoffs.
4. **LangGraph Multi-Agent Orchestration (`workflow/` & `agents/`):**
   - Nodes: `retrieve_context` → `extract_skills` (Agent 1) → `verify_skills` (Agent 2) → `reconcile` (bounded ≤ 2 iterations) → `validate_deterministic`.
   - Sequential local execution for Ollama (6GB VRAM friendly); structured Pydantic outputs with repair/retry on malformed JSON.
5. **SQLite Persistence & Versioning (`storage/`):**
   - Stores datasets, evaluation runs, AI per-JD results, human draft/locked/versioned labels, failure records, improvement proposals, and run logs.
6. **Anonymous Deliverables (`reports/`):**
   - One-page ReportLab PDF (`report.pdf`), `evaluation_labels.csv`, supporting CSV/JSON/MD artifacts, and anonymous `submission.zip` excluding `.git`, `.env`, credentials, and local paths.
