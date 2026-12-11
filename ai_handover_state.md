# AI Handover State
> Last updated: 2026-12-10 21:14

## Project Overview
SkillAudit AI: explainable, human-in-the-loop skill-tag evaluation platform auditing an existing model's tags and benchmarking a LangGraph + RAG multi-agent extraction/verification pipeline against human judgment.

## Tech Stack
- Python 3.11 (`.venv`), Streamlit, Pandas, Pydantic, Scikit-learn
- LangChain, LangGraph, Gemini API (`langchain-google-genai`), Ollama (`langchain-ollama`)
- RAG: FAISS (`faiss-cpu`), `sentence-transformers` (`all-MiniLM-L6-v2`), lexical/synonym matching
- Persistence & Reports: SQLite, ReportLab, Pytest

## Architecture
- `config/`: policy (`evaluation_policy.md` v1.0.0), frozen synonyms (`synonyms.json`), settings (`settings.py`)
- `schemas/`: Pydantic models for evaluation & agent outputs
- `rag/`: knowledge base, hybrid retriever, normalization
- `evaluation/`: deterministic 4-category classifier, micro/per-JD metrics, comparison, baselines, benchmarking
- `agents/` & `workflow/`: LangGraph state machine (Extractor, Verifier, bounded reconciliation, Failure Analyst, Improvement Agent, detached worker)
- `storage/`: SQLite persistence & repositories
- `ui/` & `app.py`: 4-page Streamlit app (Setup & AI Eval, Human Eval, Comparison, Failure Analysis & Export)
- `reports/`: 1-page anonymous PDF generator & ZIP submission packager

## Environment & Setup
- Activate venv: `.\.venv\Scripts\Activate.ps1`
- Run app: `streamlit run app.py`
- Run tests: `pytest -v`

## Current Work Focus
Project completed and documented in `project_report.md`.

## Active Task Queue
- None

## Known Issues
- Default system `python` is 3.14.7; project uses Python 3.11 (`py -3.11`) in `.venv` for full ML/FAISS compatibility.
- Live Gemini / Ollama API integration depends on user-provided credentials / local daemon at runtime.

## Completed History
- 2026-12-10 — Project marked done; generated `project_report.md`, finalized `ai_handover_state.md` and `soul.md`.
- 2026-12-10 — Phases 0–6 implemented and verified (`18 passed` in `pytest`, including Streamlit `AppTest` and FAISS `hybrid_faiss` retrieval).
