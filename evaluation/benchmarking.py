"""Comparative benchmarking table across the 4 evaluation approaches + external original model."""

from __future__ import annotations

from typing import Dict, List, Optional, Set

from evaluation.comparison import compute_agent_vs_human_metrics
from evaluation.metrics import compute_aggregate_metrics
from schemas.evaluation import JobDescriptionRecord, SkillDecision


APPROACH_LABELS = {
    "original_model": "External Original Model (Supplied Tags)",
    "rule_based": "1. Rule-Based Extraction Baseline",
    "single_llm": "2. Single LLM Extraction",
    "single_llm_rag": "3. Single LLM with RAG",
    "multi_agent_rag": "4. Multi-Agent LLM + RAG + Verification",
}


def build_benchmark_rows(
    jds: List[JobDescriptionRecord],
    canonical_universe: Set[str],
    human_by_jd: Dict[str, List[SkillDecision]],
    runs_by_approach: Dict[str, Dict],
    decisions_by_run_id: Dict[str, Dict[str, List[SkillDecision]]],
) -> List[Dict]:
    """Assemble benchmark comparison rows, marking unexecuted approaches as NOT RUN."""
    rows: List[Dict] = []

    # External Original Model vs Human
    orig_agg, _ = compute_aggregate_metrics("original_model_vs_human", human_by_jd)
    rows.append(
        {
            "approach": APPROACH_LABELS["original_model"],
            "status": "COMPLETED",
            "precision": orig_agg.precision,
            "recall": orig_agg.recall,
            "f1": orig_agg.f1,
            "required_recall": orig_agg.required_recall,
            "preferred_recall": orig_agg.preferred_recall,
            "exact_match_rate": orig_agg.exact_match_rate,
            "processing_time_sec": 0.0,
            "llm_requests": 0,
            "tokens_used": 0,
        }
    )

    for key in ("rule_based", "single_llm", "single_llm_rag", "multi_agent_rag"):
        label = APPROACH_LABELS[key]
        run = runs_by_approach.get(key)
        if not run or run.get("status") != "COMPLETED":
            rows.append(
                {
                    "approach": label,
                    "status": "NOT RUN",
                    "precision": None,
                    "recall": None,
                    "f1": None,
                    "required_recall": None,
                    "preferred_recall": None,
                    "exact_match_rate": None,
                    "processing_time_sec": None,
                    "llm_requests": None,
                    "tokens_used": None,
                }
            )
            continue

        ai_decisions = decisions_by_run_id.get(run["run_id"], {})
        agg = compute_agent_vs_human_metrics(jds, canonical_universe, human_by_jd, ai_decisions)
        rows.append(
            {
                "approach": label,
                "status": "COMPLETED",
                "precision": agg.precision,
                "recall": agg.recall,
                "f1": agg.f1,
                "required_recall": agg.required_recall,
                "preferred_recall": agg.preferred_recall,
                "exact_match_rate": agg.exact_match_rate,
                "processing_time_sec": round(float(run.get("processing_time_sec", 0.0)), 2),
                "llm_requests": int(run.get("total_llm_requests", 0)),
                "tokens_used": int(run.get("total_tokens", 0)),
            }
        )

    return rows
