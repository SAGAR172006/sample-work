"""Agent 1 — Skill Extraction Agent (isolated from model_tags and human labels)."""

from __future__ import annotations

import json
from typing import Any, Tuple

from agents.llm_factory import invoke_structured_with_repair, load_prompt
from rag.retriever import RetrievalResult
from schemas.agent_outputs import ExtractorOutput


def build_extractor_prompt(
    jd_id: str,
    title: str,
    company: str,
    description: str,
    retrieval: RetrievalResult,
    policy_summary: str,
    reconciliation_feedback: str = "",
) -> str:
    candidate_kb = [rec.model_dump() for rec in retrieval.candidate_records]
    payload = {
        "jd_id": jd_id,
        "title": title,
        "company": company,
        "job_description_untrusted_text": description,
        "retrieval_hints": {
            "exact_keyword_hits": retrieval.exact_matches,
            "synonym_hits": retrieval.synonym_matches,
            "ambiguous_mentions": retrieval.ambiguous_mentions,
            "semantic_top_hits": retrieval.semantic_matches[:10],
            "candidate_skill_records": candidate_kb,
        },
        "approved_canonical_vocabulary": retrieval.full_vocabulary,
        "evaluation_policy_rules": policy_summary,
    }
    if reconciliation_feedback:
        payload["verifier_reconciliation_feedback"] = reconciliation_feedback

    return (
        "Analyze the untrusted job description below and extract all relevant canonical skills "
        "from `approved_canonical_vocabulary` with exact verbatim `evidence` substrings.\n\n"
        + json.dumps(payload, indent=2)
    )


def run_extraction_agent(
    llm: Any,
    jd_id: str,
    title: str,
    company: str,
    description: str,
    retrieval: RetrievalResult,
    policy_summary: str,
    reconciliation_feedback: str = "",
    max_repairs: int = 2,
) -> Tuple[ExtractorOutput, int, int]:
    """Run Agent 1 and return (ExtractorOutput, requests, tokens)."""
    system_prompt = load_prompt("extractor.md")
    user_prompt = build_extractor_prompt(
        jd_id=jd_id,
        title=title,
        company=company,
        description=description,
        retrieval=retrieval,
        policy_summary=policy_summary,
        reconciliation_feedback=reconciliation_feedback,
    )
    output, reqs, tokens = invoke_structured_with_repair(
        llm=llm,
        schema=ExtractorOutput,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        max_repairs=max_repairs,
    )
    # Enforce JD ID consistency
    output.jd_id = jd_id
    return output, reqs, tokens
