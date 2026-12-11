"""Agent 2 — Verification Agent (independent audit + evidence/vocabulary verification)."""

from __future__ import annotations

import json
from typing import Any, List, Set, Tuple

from agents.llm_factory import invoke_structured_with_repair, load_prompt
from rag.retriever import RetrievalResult
from schemas.agent_outputs import ExtractorOutput, VerificationVerdict, VerifierOutput


def verify_evidence_in_description(evidence: str, description: str) -> bool:
    """Check whether supporting evidence genuinely occurs in the JD text."""
    ev = evidence.strip()
    if len(ev) < 2:
        return False
    return ev in description or ev.lower() in description.lower()


def build_verifier_prompt(
    jd_id: str,
    title: str,
    company: str,
    description: str,
    extractor_output: ExtractorOutput,
    retrieval: RetrievalResult,
    policy_summary: str,
) -> str:
    payload = {
        "jd_id": jd_id,
        "title": title,
        "company": company,
        "job_description_untrusted_text": description,
        "agent1_extractor_output": extractor_output.model_dump(),
        "approved_canonical_vocabulary": retrieval.full_vocabulary,
        "ambiguous_mentions_detected": retrieval.ambiguous_mentions,
        "evaluation_policy_rules": policy_summary,
    }
    return (
        "First form your own independent candidate list from the untrusted job description, "
        "then audit Agent 1's output item by item. Verify every skill is in `approved_canonical_vocabulary` "
        "and every `evidence` string is a verbatim substring of the job description.\n\n"
        + json.dumps(payload, indent=2)
    )


def run_verification_agent(
    llm: Any,
    jd_id: str,
    title: str,
    company: str,
    description: str,
    extractor_output: ExtractorOutput,
    retrieval: RetrievalResult,
    policy_summary: str,
    canonical_universe: Set[str],
    max_repairs: int = 2,
) -> Tuple[VerifierOutput, int, int]:
    """Run Agent 2 and apply deterministic guardrails on vocabulary & evidence."""
    system_prompt = load_prompt("verifier.md")
    user_prompt = build_verifier_prompt(
        jd_id=jd_id,
        title=title,
        company=company,
        description=description,
        extractor_output=extractor_output,
        retrieval=retrieval,
        policy_summary=policy_summary,
    )
    output, reqs, tokens = invoke_structured_with_repair(
        llm=llm,
        schema=VerifierOutput,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        max_repairs=max_repairs,
    )
    output.jd_id = jd_id

    # Deterministic post-checks on verifier output
    canonical_lower = {s.lower(): s for s in canonical_universe}
    for dec in output.verified_decisions:
        in_vocab = dec.skill.strip().lower() in canonical_lower
        if in_vocab:
            dec.skill = canonical_lower[dec.skill.strip().lower()]
        dec.in_approved_vocabulary = in_vocab
        dec.evidence_verified_in_jd = verify_evidence_in_description(dec.evidence, description)

        if not in_vocab and dec.verdict in (VerificationVerdict.ACCEPTED, VerificationVerdict.ADDED):
            dec.verdict = VerificationVerdict.REJECTED
            dec.reason = f"{dec.reason} [Deterministic check: out-of-vocabulary skill rejected]".strip()
        elif not dec.evidence_verified_in_jd and dec.verdict in (
            VerificationVerdict.ACCEPTED,
            VerificationVerdict.ADDED,
        ):
            dec.verdict = VerificationVerdict.REJECTED
            dec.reason = f"{dec.reason} [Deterministic check: evidence substring not found in JD]".strip()

    return output, reqs, tokens
