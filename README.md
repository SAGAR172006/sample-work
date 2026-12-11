# SkillAudit AI

**SkillAudit AI** is an explainable, human-in-the-loop skill-tag evaluation platform built with Python, Streamlit, LangChain, LangGraph, FAISS, Pydantic, SQLite, and ReportLab.

It serves two independent objectives:
1. **Audit an existing model's skill tags** against job descriptions and an approved canonical skill vocabulary (`skill-list.csv`).
2. **Benchmark an independent multi-agent RAG pipeline** (`Skill Extraction Agent` → `Verification Agent` → bounded reconciliation) against locked human judgment without anchoring on the original model's tags.

## Repository Structure

```text
├── app.py                     # Streamlit entry point (4-page app)
├── ui/                        # Setup, Human Evaluation, Comparison, Failure Analysis & Export
├── agents/                    # Extractor, Verifier, Failure Analyst, Improvement Agent, LLM Factory
├── workflow/                  # LangGraph state, routing, graph compiler, local SQLite worker
├── rag/                       # Knowledge base, hybrid FAISS/lexical retriever, normalizer
├── evaluation/                # Deterministic 4-category classifier, metrics, comparison, baselines
├── schemas/                   # Pydantic schemas for evaluation & agent structured outputs
├── prompts/                   # System prompts for all four agents
├── config/                    # Frozen evaluation policy (v1.0.0), synonyms.json, settings.py
├── storage/                   # SQLite schema & repositories
├── reports/                   # One-page anonymous PDF generator & ZIP submission packager
├── data/                      # Unmodified input CSVs
└── tests/                     # Deterministic unit & mock-LLM integration tests
```

## Windows PowerShell Setup & Launch

```powershell
# 1. Create and activate Python 3.11 virtual environment
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install CPU PyTorch (keeps 6GB VRAM free for local LLMs) and dependencies
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt

# 3. Configure environment variables
Copy-Item .env.example .env
# Edit .env to set GEMINI_API_KEY (or configure Ollama)

# 4. Run automated tests
pytest -v

# 5. Launch the Streamlit application
streamlit run app.py
```

## Evaluation Workflow

1. **Setup & AI Evaluation (Page 1):** Upload `job-descriptions-tagged.csv` and `skill-list.csv` (or load bundled `data/`). Configure Gemini or Ollama, launch the detached sequential worker, monitor progress, pause safely, or retry failed JDs.
2. **Human Evaluation (Page 2):** Independently classify all skills across all 50 JDs (`TP`, `FP`, `FN`, `TN`) with `REQUIRED` / `PREFERRED` tags, optional blind-labeling mode, explicit bulk-TN confirmation (with undo), save/resume, and final immutable locking.
3. **Comparison & Benchmarking (Page 3):** Unlocks after both AI and Human evaluations complete. Inspect Original Model performance, Multi-Agent AI performance, JD-level discrepancies, 4×4 confusion matrix, and benchmarking across 4 approaches.
4. **Failure Analysis & Export (Page 4):** Categorize Original Model and AI errors, review human-approved improvement proposals, compare versioned runs, and download the anonymous 1-page `report.pdf`, `evaluation_labels.csv`, and `submission.zip`.
