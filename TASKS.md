# SkillAudit AI — Development Checklist

## Phase 0 — Repository and Dataset Inspection
- [x] Inspect workspace and Python environments (Python 3.11 selected for ML/FAISS compatibility)
- [x] Inspect `job-descriptions-tagged.csv` (50 rows, 5 columns) and `skill-list.csv` (54 canonical skills)
- [x] Copy datasets unmodified into `data/`
- [x] Identify normalization cases (synonyms, spelling, OOV soft skills, ambiguous aliases)
- [x] Create `DESIGN.md`, `TASKS.md`, `requirements.txt`, `.env.example`, `.gitignore`
- [x] Install and verify Python dependencies in `.venv`

## Phase 1 — Core Evaluation Engine
- [x] Implement `config/settings.py`, `config/evaluation_policy.md`, `config/synonyms.json`
- [x] Implement `schemas/evaluation.py` and `schemas/agent_outputs.py`
- [x] Implement CSV validation, dataset hashing, and `rag/normalization.py`
- [x] Implement `evaluation/classifier.py`, `evaluation/metrics.py`, `evaluation/comparison.py`
- [x] Implement `storage/database.py` and `storage/repositories.py`
- [x] Write and pass Phase 1 unit tests

## Phase 2 — Human Evaluation & Setup Frontend
- [x] Implement `app.py` (4-page navigation, isolation guards, session state)
- [x] Implement `ui/setup.py` (CSV upload, validation display, provider/model config, detached worker controls)
- [x] Implement `ui/human_evaluation.py` (4-category sorting, blind mode, Required/Preferred, bulk TN with undo, save/resume, locking, versioned edits)

## Phase 3 — Multi-Agent AI Backend & RAG
- [x] Implement `rag/knowledge_base.py` and `rag/retriever.py` (hybrid retrieval + persistent FAISS)
- [x] Implement prompts in `prompts/`
- [x] Implement `agents/extractor.py`, `agents/verifier.py`, and `agents/llm_factory.py` with structured output validation & repair
- [x] Implement `workflow/state.py`, `workflow/routing.py`, `workflow/graph.py`, `workflow/worker.py`
- [x] Wire live AI evaluation worker/progress & retry/resume into `ui/setup.py`

## Phase 4 — Comparison & Benchmarking
- [x] Implement `evaluation/baseline.py` and `evaluation/benchmarking.py` (4 configurable approaches)
- [x] Implement `ui/comparison.py` (Section A Original Model, Section B Multi-Agent, Section C JD-wise table, Section D 4x4 Confusion Matrix)

## Phase 5 — Failure Analysis & Iterative Improvements
- [x] Implement `agents/failure_analyst.py` and `agents/improvement_agent.py`
- [x] Implement `ui/failure_analysis.py` (taxonomy analysis, error records, improvement plan approval, versioned retesting)

## Phase 6 — Reports, Export & Final Verification
- [x] Implement `reports/report_generator.py` (1-page anonymous `report.pdf`)
- [x] Implement `reports/export.py` (`evaluation_labels.csv`, supporting artifacts, anonymous `submission.zip`)
- [x] Write `README.md` and `AI_USAGE.md`
- [x] Run full pytest suite (18/18 passing including Streamlit `AppTest` smoke check)
