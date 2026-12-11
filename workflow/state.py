"""LangGraph state definition for per-JD multi-agent skill evaluation."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, TypedDict


class SkillEvalGraphState(TypedDict, total=False):
    jd_id: str
    title: str
    company: str
    description: str
    canonical_skills: List[str]
    policy_summary: str

    # Retrieval context
    retrieval_result: Dict[str, Any]

    # Agent outputs
    extractor_output: Optional[Dict[str, Any]]
    verifier_output: Optional[Dict[str, Any]]
    reconciliation_attempt: int
    max_reconciliation_attempts: int
    reconciliation_feedback: str

    # Final validated relevant canonical skills
    final_expected_skills: List[Dict[str, Any]]
    final_ambiguous_cases: List[Dict[str, Any]]
    agent_trace: List[Dict[str, Any]]

    # Telemetry
    llm_requests: int
    tokens_used: int
    current_agent: str
    error_message: str
