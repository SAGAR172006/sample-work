"""Agent 4 — Improvement Agent proposing targeted, human-approved pipeline improvements."""

from __future__ import annotations

import json
import uuid
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from agents.llm_factory import invoke_structured_with_repair, load_prompt
from schemas.agent_outputs import (
    ErrorCategory,
    FailureRecord,
    ImprovementPlan,
    ImprovementProposal,
)


def _deterministic_proposals_from_errors(records: List[FailureRecord]) -> ImprovementPlan:
    """Generate grounded improvement proposals from observed error distributions."""
    ai_records = [r for r in records if r.track == "MULTI_AGENT_AI"]
    orig_records = [r for r in records if r.track == "ORIGINAL_MODEL"]
    target_records = ai_records if ai_records else orig_records

    counts = Counter(r.error_category.value for r in target_records)
    proposals: List[ImprovementProposal] = []

    if counts.get(ErrorCategory.PREFERRED_SKILL_OMISSION.value, 0) > 0:
        examples = [r.jd_id for r in target_records if r.error_category == ErrorCategory.PREFERRED_SKILL_OMISSION][:3]
        proposals.append(
            ImprovementProposal(
                proposal_id=f"prop_{uuid.uuid4().hex[:8]}",
                title="Add dedicated preferred-skill clause audit in Verifier",
                target_component="prompts",
                priority="HIGH",
                rationale=(
                    f"Observed {counts[ErrorCategory.PREFERRED_SKILL_OMISSION.value]} preferred-skill omissions "
                    f"(e.g. {', '.join(examples)})."
                ),
                proposed_change="Update prompts/extractor.md and prompts/verifier.md to run a dedicated scan for 'Bonus', 'Nice to have', and 'is a plus' phrases.",
                regression_tests=["Verify preferred skills in JD001, JD003, JD029 are classified as PREFERRED."],
                success_criteria="Increase Preferred-Skill Recall by >= 10% without reducing Precision.",
            )
        )

    if counts.get(ErrorCategory.UNSUPPORTED_SKILL_HALLUCINATION.value, 0) > 0 or counts.get(ErrorCategory.INVALID_VOCABULARY.value, 0) > 0:
        proposals.append(
            ImprovementProposal(
                proposal_id=f"prop_{uuid.uuid4().hex[:8]}",
                title="Strengthen company/title anti-hallucination & vocabulary guardrails",
                target_component="verification",
                priority="HIGH",
                rationale="Observed unsupported skill hallucinations or invalid vocabulary predictions.",
                proposed_change="Require Verifier to reject any candidate skill whose evidence appears only in title/company metadata rather than responsibilities/requirements.",
                regression_tests=["Verify company-name distractor JDs (e.g., Kosha Fintech, Lumen Cloud Systems) emit zero unsupported domain tags."],
                success_criteria="Reduce False Positives and increase Precision by >= 5%.",
            )
        )

    if counts.get(ErrorCategory.SYNONYM_OR_ABBREVIATION_MISUNDERSTANDING.value, 0) > 0:
        proposals.append(
            ImprovementProposal(
                proposal_id=f"prop_{uuid.uuid4().hex[:8]}",
                title="Expand versioned synonym & contextual disambiguation dictionary",
                target_component="synonyms",
                priority="MEDIUM",
                rationale="Observed synonym/abbreviation mismatches between extracted/predicted tags and canonical skills.",
                proposed_change="Review ambiguous aliases in config/synonyms.json and add contextual disambiguation notes for Verifier.",
                regression_tests=["Run test_normalization.py covering JS, Node, ML, Excel, Postgres, API, and Java vs JavaScript."],
                success_criteria="Zero synonym-related disagreements on benchmarked JDs.",
            )
        )

    if not proposals:
        proposals.append(
            ImprovementProposal(
                proposal_id=f"prop_{uuid.uuid4().hex[:8]}",
                title="Maintain baseline prompt & retrieval configuration with regression monitoring",
                target_component="validation",
                priority="LOW",
                rationale="No high-severity error clusters detected in current run.",
                proposed_change="Preserve current prompt/RAG versions and monitor future dataset uploads.",
                regression_tests=["Run full pytest deterministic & mock-agent test suite."],
                success_criteria="Maintain >= 95% Non-TN Agreement on locked baseline.",
            )
        )

    return ImprovementPlan(
        summary=f"Generated {len(proposals)} grounded improvement proposals from {len(target_records)} categorized error records.",
        proposals=proposals,
    )


def generate_improvement_plan(
    records: List[FailureRecord],
    metrics_summary: Dict[str, Any],
    llm: Optional[Any] = None,
    max_repairs: int = 2,
) -> Tuple[ImprovementPlan, int, int]:
    """Generate an ImprovementPlan requiring human approval before any code/policy changes."""
    if llm is None or not records:
        return _deterministic_proposals_from_errors(records), 0, 0

    try:
        system_prompt = load_prompt("improvement_agent.md")
        counts = dict(Counter(f"{r.track}:{r.error_category.value}" for r in records))
        payload = {
            "error_distribution": counts,
            "metrics_summary": metrics_summary,
            "sample_failures": [r.model_dump() for r in records[:25]],
        }
        plan, reqs, toks = invoke_structured_with_repair(
            llm=llm,
            schema=ImprovementPlan,
            system_prompt=system_prompt,
            user_prompt=json.dumps(payload, indent=2),
            max_repairs=max_repairs,
        )
        for prop in plan.proposals:
            prop.status = "PENDING_APPROVAL"
            if not prop.proposal_id:
                prop.proposal_id = f"prop_{uuid.uuid4().hex[:8]}"
        return plan, reqs, toks
    except Exception:
        return _deterministic_proposals_from_errors(records), 0, 0
