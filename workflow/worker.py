"""Persistent sequential AI evaluation runner and detached local CLI worker."""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Set

from agents.llm_factory import create_chat_model
from config.settings import get_settings
from evaluation.baseline import extract_skills_rule_based, run_single_llm_extraction
from evaluation.classifier import build_decisions_for_jd
from rag.knowledge_base import SkillKnowledgeBase
from rag.retriever import HybridSkillRetriever
from schemas.evaluation import JobDescriptionRecord, SkillDecision, SkillImportance
from storage.repositories import SkillAuditRepository
from workflow.graph import build_skill_eval_graph


def run_evaluation_job(
    repo: SkillAuditRepository,
    run_id: str,
    jds: List[JobDescriptionRecord],
    canonical_skills: List[str],
    approach: str = "multi_agent_rag",
    provider: str = "gemini",
    model_name: str = "gemini-2.5-flash",
    api_key: str = "",
    base_url: str = "",
    only_jd_ids: Optional[Set[str]] = None,
    llm_override: Optional[Any] = None,
    use_embeddings: bool = True,
    on_progress: Optional[Callable[[str, str, int, int], None]] = None,
) -> Dict[str, int]:
    """Execute evaluation sequentially over JDs, persisting each JD atomically to SQLite."""
    settings = get_settings()
    kb = SkillKnowledgeBase(canonical_skills=canonical_skills, kb_version=settings.kb_version)
    policy_summary = kb.policy_text
    canonical_set = set(canonical_skills)

    retriever: Optional[HybridSkillRetriever] = None
    if approach in ("multi_agent_rag", "single_llm_rag"):
        retriever = HybridSkillRetriever(kb=kb, use_embeddings=use_embeddings)

    llm = llm_override
    if llm is None and approach != "rule_based":
        llm = create_chat_model(
            provider=provider,
            model_name=model_name,
            api_key=api_key,
            base_url=base_url,
            temperature=0.0,
        )

    existing_results = {r["jd_id"]: r for r in repo.load_ai_jd_results(run_id)}
    target_jds = [
        jd
        for jd in jds
        if (only_jd_ids is None or jd.jd_id in only_jd_ids)
        and existing_results.get(jd.jd_id, {}).get("status") != "COMPLETED"
    ]

    repo.update_run_progress(run_id, status="RUNNING", current_agent="Initializing")

    def _progress_cb(jd_id: str, agent_name: str) -> None:
        repo.update_run_progress(run_id, current_jd_id=jd_id, current_agent=agent_name)
        if on_progress:
            run_row = repo.get_run(run_id) or {}
            on_progress(
                jd_id,
                agent_name,
                int(run_row.get("completed_jds", 0)),
                int(run_row.get("failed_jds", 0)),
            )

    graph = None
    if approach == "multi_agent_rag":
        assert retriever is not None
        graph = build_skill_eval_graph(
            llm=llm,
            retriever=retriever,
            canonical_skills=canonical_skills,
            policy_summary=policy_summary,
            max_reconciliation_attempts=settings.max_reconciliation_attempts,
            max_repair_retries=settings.max_repair_retries,
            progress_callback=_progress_cb,
        )

    processed_now = 0
    failed_now = 0

    for jd in target_jds:
        # Check for safe pause/stop signal persisted in SQLite
        run_state = repo.get_run(run_id)
        if run_state and run_state.get("status") == "PAUSED":
            repo.append_log(run_id, "Run paused safely by user.", jd_id=jd.jd_id, agent_name="Worker")
            return {"processed": processed_now, "failed": failed_now, "stopped": 1}

        t0 = time.perf_counter()
        repo.update_run_progress(run_id, current_jd_id=jd.jd_id, current_agent="Starting JD")

        try:
            if approach == "rule_based":
                _progress_cb(jd.jd_id, "Rule-Based Baseline")
                expected_skills, rel_imp, ev_map = extract_skills_rule_based(jd, kb)
                ambig_cases: List[Dict] = []
                trace: Dict[str, Any] = {"approach": "rule_based"}
                reqs, toks = 0, 0
            elif approach in ("single_llm", "single_llm_rag"):
                _progress_cb(jd.jd_id, "Single LLM" + (" + RAG" if retriever else ""))
                expected_skills, rel_imp, ev_map, reqs, toks = run_single_llm_extraction(
                    llm=llm,
                    jd=jd,
                    canonical_skills=canonical_skills,
                    policy_summary=policy_summary,
                    retriever=retriever,
                    max_repairs=settings.max_repair_retries,
                )
                ambig_cases = []
                trace = {"approach": approach}
            else:
                assert graph is not None
                out_state = graph.invoke(
                    {
                        "jd_id": jd.jd_id,
                        "title": jd.title,
                        "company": jd.company,
                        "description": jd.description,
                        "canonical_skills": canonical_skills,
                        "policy_summary": policy_summary,
                        "reconciliation_attempt": 0,
                        "max_reconciliation_attempts": settings.max_reconciliation_attempts,
                        "llm_requests": 0,
                        "tokens_used": 0,
                        "agent_trace": [],
                    }
                )
                expected_skills = out_state.get("final_expected_skills", [])
                ambig_cases = out_state.get("final_ambiguous_cases", [])
                rel_imp = {
                    item["skill"]: SkillImportance(item["importance"])
                    for item in expected_skills
                }
                ev_map = {item["skill"]: item.get("evidence", "") for item in expected_skills}
                trace = {"steps": out_state.get("agent_trace", [])}
                reqs = int(out_state.get("llm_requests", 0))
                toks = int(out_state.get("tokens_used", 0))

            decisions: List[SkillDecision] = build_decisions_for_jd(
                jd=jd,
                canonical_universe=canonical_set,
                relevant_importance=rel_imp,
                evidence_map=ev_map,
            )
            elapsed = time.perf_counter() - t0
            repo.save_ai_jd_result(
                run_id=run_id,
                jd_id=jd.jd_id,
                status="COMPLETED",
                expected_skills=expected_skills,
                ambiguous_cases=ambig_cases,
                decisions=decisions,
                agent_trace=trace,
                llm_requests=reqs,
                tokens_used=toks,
                latency_sec=elapsed,
            )
            repo.append_log(
                run_id,
                f"Completed {jd.jd_id}: extracted {len(expected_skills)} canonical skills.",
                jd_id=jd.jd_id,
                agent_name="Worker",
            )
            processed_now += 1
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            repo.save_ai_jd_result(
                run_id=run_id,
                jd_id=jd.jd_id,
                status="FAILED",
                expected_skills=[],
                ambiguous_cases=[],
                decisions=[],
                agent_trace={},
                error_message=str(exc),
                latency_sec=elapsed,
            )
            repo.append_log(
                run_id,
                f"Failed {jd.jd_id}: {exc}",
                jd_id=jd.jd_id,
                agent_name="Worker",
                level="ERROR",
            )
            failed_now += 1

    final_run = repo.get_run(run_id) or {}
    final_status = (
        "COMPLETED"
        if int(final_run.get("failed_jds", 0)) == 0
        and int(final_run.get("completed_jds", 0)) >= len(jds)
        else "PARTIAL"
    )
    repo.update_run_progress(
        run_id,
        status=final_status,
        current_jd_id="",
        current_agent="Idle",
    )
    return {"processed": processed_now, "failed": failed_now, "stopped": 0}


def main() -> None:
    parser = argparse.ArgumentParser(description="SkillAudit AI local sequential worker")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--dataset-hash", required=True)
    parser.add_argument("--db-path", default="")
    parser.add_argument("--only-failed", action="store_true")
    args = parser.parse_args()

    repo = SkillAuditRepository(db_path=args.db_path or None)
    loaded = repo.load_dataset(args.dataset_hash)
    run_row = repo.get_run(args.run_id)
    if not loaded or not run_row:
        sys.exit(1)

    _, jds, canonical_skills = loaded
    only_ids: Optional[Set[str]] = None
    if args.only_failed:
        results = repo.load_ai_jd_results(args.run_id)
        only_ids = {r["jd_id"] for r in results if r["status"] == "FAILED"}

    api_key = os.environ.get("SKILLAUDIT_RUNTIME_API_KEY", "") or os.environ.get("GEMINI_API_KEY", "")
    base_url = os.environ.get("SKILLAUDIT_RUNTIME_BASE_URL", "") or os.environ.get("OLLAMA_BASE_URL", "")

    run_evaluation_job(
        repo=repo,
        run_id=args.run_id,
        jds=jds,
        canonical_skills=canonical_skills,
        approach=run_row["approach"],
        provider=run_row["provider"],
        model_name=run_row["model_name"],
        api_key=api_key,
        base_url=base_url,
        only_jd_ids=only_ids,
    )


if __name__ == "__main__":
    main()
