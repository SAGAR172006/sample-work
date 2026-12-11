"""LangGraph stateful multi-agent workflow: RAG -> Extractor -> Verifier -> Reconciliation -> Deterministic Validation."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Set

from langgraph.graph import END, START, StateGraph

from agents.extractor import run_extraction_agent
from agents.verifier import run_verification_agent, verify_evidence_in_description
from rag.retriever import HybridSkillRetriever, RetrievalResult
from schemas.agent_outputs import ExtractorOutput, VerificationVerdict, VerifierOutput
from schemas.evaluation import SkillImportance
from workflow.routing import route_after_verification
from workflow.state import SkillEvalGraphState


def build_skill_eval_graph(
    llm: Any,
    retriever: HybridSkillRetriever,
    canonical_skills: List[str],
    policy_summary: str,
    max_reconciliation_attempts: int = 2,
    max_repair_retries: int = 2,
    progress_callback: Optional[Callable[[str, str], None]] = None,
):
    """Compile a LangGraph StateGraph for independent JD skill extraction and verification."""
    canonical_set: Set[str] = set(canonical_skills)
    canonical_lower: Dict[str, str] = {s.lower(): s for s in canonical_skills}

    def _notify(agent_name: str, jd_id: str) -> None:
        if progress_callback:
            progress_callback(jd_id, agent_name)

    def retrieve_node(state: SkillEvalGraphState) -> Dict[str, Any]:
        jd_id = state["jd_id"]
        _notify("RAG Retriever", jd_id)
        res = retriever.retrieve(state["description"])
        trace = list(state.get("agent_trace") or [])
        trace.append(
            {
                "step": "retrieve_context",
                "backend": res.retrieval_backend,
                "exact_matches": res.exact_matches,
                "synonym_matches": res.synonym_matches,
                "ambiguous_mentions": res.ambiguous_mentions,
                "top_semantic": res.semantic_matches[:8],
            }
        )
        return {
            "retrieval_result": res.model_dump(),
            "current_agent": "RAG Retriever",
            "agent_trace": trace,
        }

    def extract_node(state: SkillEvalGraphState) -> Dict[str, Any]:
        jd_id = state["jd_id"]
        _notify("Agent 1: Extraction", jd_id)
        retrieval = RetrievalResult.model_validate(state["retrieval_result"])
        out, reqs, toks = run_extraction_agent(
            llm=llm,
            jd_id=jd_id,
            title=state["title"],
            company=state["company"],
            description=state["description"],
            retrieval=retrieval,
            policy_summary=policy_summary,
            reconciliation_feedback=state.get("reconciliation_feedback", ""),
            max_repairs=max_repair_retries,
        )
        trace = list(state.get("agent_trace") or [])
        trace.append(
            {
                "step": "extract_skills",
                "attempt": state.get("reconciliation_attempt", 0),
                "extracted_count": len(out.expected_skills),
                "extracted_skills": [s.model_dump() for s in out.expected_skills],
                "ambiguous_cases": [a.model_dump() for a in out.ambiguous_cases],
            }
        )
        return {
            "extractor_output": out.model_dump(),
            "current_agent": "Agent 1: Extraction",
            "llm_requests": int(state.get("llm_requests", 0)) + reqs,
            "tokens_used": int(state.get("tokens_used", 0)) + toks,
            "agent_trace": trace,
        }

    def verify_node(state: SkillEvalGraphState) -> Dict[str, Any]:
        jd_id = state["jd_id"]
        _notify("Agent 2: Verification", jd_id)
        retrieval = RetrievalResult.model_validate(state["retrieval_result"])
        ext_out = ExtractorOutput.model_validate(state["extractor_output"])
        ver_out, reqs, toks = run_verification_agent(
            llm=llm,
            jd_id=jd_id,
            title=state["title"],
            company=state["company"],
            description=state["description"],
            extractor_output=ext_out,
            retrieval=retrieval,
            policy_summary=policy_summary,
            canonical_universe=canonical_set,
            max_repairs=max_repair_retries,
        )
        trace = list(state.get("agent_trace") or [])
        trace.append(
            {
                "step": "verify_skills",
                "attempt": state.get("reconciliation_attempt", 0),
                "requires_reconciliation": ver_out.requires_reconciliation,
                "decisions": [d.model_dump() for d in ver_out.verified_decisions],
                "disagreement_notes": ver_out.disagreement_notes,
            }
        )
        return {
            "verifier_output": ver_out.model_dump(),
            "current_agent": "Agent 2: Verification",
            "llm_requests": int(state.get("llm_requests", 0)) + reqs,
            "tokens_used": int(state.get("tokens_used", 0)) + toks,
            "agent_trace": trace,
        }

    def reconcile_node(state: SkillEvalGraphState) -> Dict[str, Any]:
        jd_id = state["jd_id"]
        next_attempt = int(state.get("reconciliation_attempt", 0)) + 1
        _notify(f"Reconciliation ({next_attempt}/{max_reconciliation_attempts})", jd_id)
        ver_out = VerifierOutput.model_validate(state["verifier_output"])
        feedback_lines = [
            f"Reconciliation round {next_attempt}:",
            *[
                f"- {d.skill}: {d.verdict.value} ({d.reason})"
                for d in ver_out.verified_decisions
                if d.verdict != VerificationVerdict.ACCEPTED
            ],
            *ver_out.disagreement_notes,
        ]
        trace = list(state.get("agent_trace") or [])
        trace.append({"step": "reconcile", "round": next_attempt, "feedback": feedback_lines})
        return {
            "reconciliation_attempt": next_attempt,
            "reconciliation_feedback": "\n".join(feedback_lines),
            "current_agent": f"Reconciliation ({next_attempt})",
            "agent_trace": trace,
        }

    def finalize_node(state: SkillEvalGraphState) -> Dict[str, Any]:
        jd_id = state["jd_id"]
        _notify("Deterministic Validation", jd_id)
        ver_out = VerifierOutput.model_validate(state["verifier_output"])
        ext_out = ExtractorOutput.model_validate(state["extractor_output"])
        description = state["description"]

        # Keep ACCEPTED and ADDED skills that pass canonical membership & evidence check
        final_by_skill: Dict[str, Dict[str, Any]] = {}
        ambiguous_cases = [a.model_dump() for a in ext_out.ambiguous_cases] + [
            a.model_dump() for a in ver_out.ambiguous_cases
        ]

        for dec in ver_out.verified_decisions:
            if dec.verdict == VerificationVerdict.REQUIRES_REVIEW:
                ambiguous_cases.append(
                    {
                        "mention": dec.skill,
                        "candidate_skills": [dec.skill] if dec.skill in canonical_set else [],
                        "reason": dec.reason or "Unresolved verifier disagreement after reconciliation.",
                    }
                )
                continue

            if dec.verdict not in (VerificationVerdict.ACCEPTED, VerificationVerdict.ADDED):
                continue

            canon = canonical_lower.get(dec.skill.strip().lower())
            if not canon:
                continue
            if not verify_evidence_in_description(dec.evidence, description):
                continue

            imp = dec.importance.upper().strip()
            if imp not in (SkillImportance.REQUIRED.value, SkillImportance.PREFERRED.value):
                imp = SkillImportance.REQUIRED.value

            existing = final_by_skill.get(canon)
            if existing is None or (
                existing["importance"] == SkillImportance.PREFERRED.value
                and imp == SkillImportance.REQUIRED.value
            ):
                final_by_skill[canon] = {
                    "skill": canon,
                    "importance": imp,
                    "evidence": dec.evidence.strip(),
                    "reason": dec.reason.strip(),
                    "verdict": dec.verdict.value,
                }

        final_list = [final_by_skill[s] for s in canonical_skills if s in final_by_skill]
        trace = list(state.get("agent_trace") or [])
        trace.append(
            {
                "step": "finalize_deterministic",
                "accepted_skills": [item["skill"] for item in final_list],
                "ambiguous_count": len(ambiguous_cases),
            }
        )
        return {
            "final_expected_skills": final_list,
            "final_ambiguous_cases": ambiguous_cases,
            "current_agent": "Completed",
            "agent_trace": trace,
        }

    graph = StateGraph(SkillEvalGraphState)
    graph.add_node("retrieve_context", retrieve_node)
    graph.add_node("extract_skills", extract_node)
    graph.add_node("verify_skills", verify_node)
    graph.add_node("reconcile", reconcile_node)
    graph.add_node("finalize", finalize_node)

    graph.add_edge(START, "retrieve_context")
    graph.add_edge("retrieve_context", "extract_skills")
    graph.add_edge("extract_skills", "verify_skills")
    graph.add_conditional_edges(
        "verify_skills",
        route_after_verification,
        {"reconcile": "reconcile", "finalize": "finalize"},
    )
    graph.add_edge("reconcile", "extract_skills")
    graph.add_edge("finalize", END)

    return graph.compile()
