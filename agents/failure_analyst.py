"""Agent 3 — Failure Analysis Agent for categorizing Original Model and Multi-Agent AI errors."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from agents.llm_factory import invoke_structured_with_repair, load_prompt
from rag.normalization import load_synonym_config
from schemas.agent_outputs import (
    ErrorCategory,
    FailureAnalysisReport,
    FailureRecord,
)
from schemas.evaluation import JobDescriptionRecord, SkillCategory, SkillDecision, SkillImportance


def _classify_original_model_error(
    jd: JobDescriptionRecord,
    dec: SkillDecision,
    synonym_cfg: Dict,
) -> FailureRecord:
    """Deterministically categorize an Original Model FP or FN against human ground truth."""
    raw_tag = dec.raw_predicted_tag or dec.skill_key
    ambiguous_map = synonym_cfg.get("ambiguous_aliases", {})
    not_equiv_map = synonym_cfg.get("not_equivalent", {})
    desc_low = jd.description.lower()

    if dec.category == SkillCategory.FP:
        if dec.is_oov:
            if raw_tag.lower() in ambiguous_map:
                return FailureRecord(
                    jd_id=jd.jd_id,
                    skill=dec.skill_key,
                    track="ORIGINAL_MODEL",
                    human_category="FP",
                    model_or_ai_category="PREDICTED",
                    error_category=ErrorCategory.SYNONYM_OR_ABBREVIATION_MISUNDERSTANDING,
                    secondary_category=ErrorCategory.INVALID_VOCABULARY,
                    evidence=dec.evidence or f"Predicted ambiguous tag '{raw_tag}'",
                    suspected_root_cause=f"Model emitted underspecified alias '{raw_tag}' not equivalent under frozen policy.",
                    cause_status="DEMONSTRATED",
                    recommended_fix="Map/clarify ambiguous shorthand only when JD context confirms exact canonical skill.",
                    validation_method="Check precision on ambiguous alias subset.",
                )
            return FailureRecord(
                jd_id=jd.jd_id,
                skill=dec.skill_key,
                track="ORIGINAL_MODEL",
                human_category="FP",
                model_or_ai_category="PREDICTED",
                error_category=ErrorCategory.INVALID_VOCABULARY,
                evidence=dec.evidence or f"Raw model tag '{raw_tag}' absent from approved skill-list.csv",
                suspected_root_cause=f"Original model predicted out-of-vocabulary soft/generic skill '{raw_tag}'.",
                cause_status="DEMONSTRATED",
                recommended_fix="Enforce canonical vocabulary constraint or post-prediction schema filtering.",
                validation_method="Verify zero OOV predictions on re-evaluation.",
            )

        # Canonical skill predicted by model, rejected by human -> check company/title/overlapping confusion
        company_tokens = [t for t in re.split(r"\W+", jd.company.lower()) if len(t) > 2]
        if dec.skill_key in not_equiv_map and any(alt.lower() in desc_low for alt in not_equiv_map[dec.skill_key]):
            return FailureRecord(
                jd_id=jd.jd_id,
                skill=dec.skill_key,
                track="ORIGINAL_MODEL",
                human_category="FP",
                model_or_ai_category="PREDICTED",
                error_category=ErrorCategory.OVERLAPPING_SKILL_NAME_CONFUSION,
                evidence=f"JD mentions distinct related skill while model predicted '{dec.skill_key}'.",
                suspected_root_cause="Model confused semantically related but distinct canonical skills.",
                cause_status="DEMONSTRATED",
                recommended_fix="Add explicit negative-equivalence distinctions in retrieval/prompting.",
                validation_method="Retest overlapping skill pairs (e.g., Java vs JavaScript, Research vs User Research).",
            )

        return FailureRecord(
            jd_id=jd.jd_id,
            skill=dec.skill_key,
            track="ORIGINAL_MODEL",
            human_category="FP",
            model_or_ai_category="PREDICTED",
            error_category=ErrorCategory.UNSUPPORTED_SKILL_HALLUCINATION,
            evidence=dec.evidence or f"'{dec.skill_key}' absent from JD text (company='{jd.company}', title='{jd.title}').",
            suspected_root_cause=(
                f"Model hallucinated '{dec.skill_key}' without JD support, likely inferred from company/domain context ({jd.company})."
                if any(tok in ("cloud", "ai", "fintech", "logistics", "mobility") for tok in company_tokens)
                else f"Model hallucinated unsupported skill '{dec.skill_key}' not present in JD text."
            ),
            cause_status="DEMONSTRATED",
            recommended_fix="Require verbatim JD textual evidence before emitting any skill tag.",
            validation_method="Audit FP rate on JDs with domain-suggestive company names.",
        )

    # FN: missed relevant skill
    if dec.importance == SkillImportance.PREFERRED:
        return FailureRecord(
            jd_id=jd.jd_id,
            skill=dec.skill_key,
            track="ORIGINAL_MODEL",
            human_category="FN",
            model_or_ai_category="NOT_PREDICTED",
            error_category=ErrorCategory.PREFERRED_SKILL_OMISSION,
            evidence=dec.evidence or f"Preferred skill '{dec.skill_key}' missed by original model.",
            suspected_root_cause="Original model systematically drops optional/bonus/nice-to-have skills.",
            cause_status="DEMONSTRATED",
            recommended_fix="Add explicit extraction clause for 'Bonus', 'Nice to have', and 'is a plus' sentences.",
            validation_method="Track Preferred-Skill Recall across all JDs.",
        )

    return FailureRecord(
        jd_id=jd.jd_id,
        skill=dec.skill_key,
        track="ORIGINAL_MODEL",
        human_category="FN",
        model_or_ai_category="NOT_PREDICTED",
        error_category=ErrorCategory.REQUIRED_SKILL_OMISSION,
        evidence=dec.evidence or f"Required skill '{dec.skill_key}' missed by original model.",
        suspected_root_cause="Original model omitted an explicitly required skill from the JD.",
        cause_status="DEMONSTRATED",
        recommended_fix="Increase extraction coverage and verify all required skill clauses.",
        validation_method="Track Required-Skill Recall and Miss Rate.",
    )


def _classify_ai_disagreement(
    jd: JobDescriptionRecord,
    row: Dict,
    trace_data: Optional[Dict] = None,
) -> FailureRecord:
    """Deterministically assign one primary error category to a Human vs AI disagreement."""
    h_cat = row["human_category"]
    a_cat = row["ai_category"]
    skill = row["skill"]
    h_imp = row.get("human_importance", "NONE")
    evidence = row.get("evidence", "") or ""
    desc_low = jd.description.lower()

    # Check agent trace for disagreement / rejection notes
    trace_notes = json.dumps(trace_data or {}).lower()

    if h_cat in ("TP", "FN") and a_cat in ("FP", "TN"):
        # Human says Relevant; AI said Not Relevant (omission)
        if "rejected" in trace_notes and skill.lower() in trace_notes:
            err_cat = ErrorCategory.AGENT_DISAGREEMENT
            cause = f"Verification/reconciliation rejected '{skill}' despite human marking it relevant."
            status = "DEMONSTRATED"
        elif h_imp == "PREFERRED":
            err_cat = ErrorCategory.PREFERRED_SKILL_OMISSION
            cause = f"AI missed preferred/optional skill '{skill}'."
            status = "HYPOTHESIS"
        elif skill.lower() not in desc_low:
            err_cat = ErrorCategory.SYNONYM_OR_ABBREVIATION_MISUNDERSTANDING
            cause = f"Canonical term '{skill}' is not verbatim in JD; AI may have missed synonym or implicit context."
            status = "HYPOTHESIS"
        else:
            err_cat = ErrorCategory.REQUIRED_SKILL_OMISSION
            cause = f"AI omitted required skill '{skill}' present in JD."
            status = "HYPOTHESIS"

        return FailureRecord(
            jd_id=jd.jd_id,
            skill=skill,
            track="MULTI_AGENT_AI",
            human_category=h_cat,
            model_or_ai_category=a_cat,
            error_category=err_cat,
            evidence=evidence,
            suspected_root_cause=cause,
            cause_status=status,
            recommended_fix="Refine extractor/verifier prompts and retrieval recall for omitted clauses.",
            validation_method="Re-run on disagreement JDs and compare Non-TN Agreement.",
        )

    # Human says Not Relevant (FP/TN); AI said Relevant (TP/FN)
    if any(cue in desc_low for cue in ("not required", "not expected", "unnecessary")):
        err_cat = ErrorCategory.NEGATION_OR_CONTEXT_MISUNDERSTANDING
        cause = f"JD contains negation phrasing that AI may have misinterpreted for '{skill}'."
        status = "HYPOTHESIS"
    elif skill.lower() not in desc_low:
        err_cat = ErrorCategory.UNSUPPORTED_SKILL_HALLUCINATION
        cause = f"AI accepted '{skill}' without direct lexical support in JD."
        status = "DEMONSTRATED"
    else:
        err_cat = ErrorCategory.HUMAN_LABELING_AMBIGUITY
        cause = f"Term '{skill}' appears in JD text, suggesting contextual ambiguity between AI and human judgment."
        status = "HYPOTHESIS"

    return FailureRecord(
        jd_id=jd.jd_id,
        skill=skill,
        track="MULTI_AGENT_AI",
        human_category=h_cat,
        model_or_ai_category=a_cat,
        error_category=err_cat,
        evidence=evidence,
        suspected_root_cause=cause,
        cause_status=status,
        recommended_fix="Tighten verifier context and negation rules.",
        validation_method="Inspect JD trace and retest precision.",
    )


def analyze_failures(
    jds: List[JobDescriptionRecord],
    human_by_jd: Dict[str, List[SkillDecision]],
    comparison_rows: List[Dict],
    ai_traces_by_jd: Optional[Dict[str, Dict]] = None,
    llm: Optional[Any] = None,
    max_repairs: int = 2,
) -> Tuple[FailureAnalysisReport, int, int]:
    """Produce complete failure records for both Original Model and Multi-Agent AI."""
    synonym_cfg = load_synonym_config()
    jd_map = {j.jd_id: j for j in jds}
    ai_traces_by_jd = ai_traces_by_jd or {}
    records: List[FailureRecord] = []

    # 1. Original Model Errors (against Human ground truth)
    for jd_id in sorted(human_by_jd.keys()):
        jd = jd_map.get(jd_id)
        if not jd:
            continue
        for dec in human_by_jd[jd_id]:
            if dec.category in (SkillCategory.FP, SkillCategory.FN):
                records.append(_classify_original_model_error(jd, dec, synonym_cfg))

    # 2. Multi-Agent AI vs Human Disagreements
    for row in comparison_rows:
        if row["match"]:
            continue
        jd = jd_map.get(row["jd_id"])
        if not jd:
            continue
        records.append(
            _classify_ai_disagreement(jd, row, trace_data=ai_traces_by_jd.get(row["jd_id"]))
        )

    # Summarize top patterns deterministically
    orig_counts: Dict[str, List[str]] = {}
    ai_counts: Dict[str, List[str]] = {}
    for rec in records:
        target = orig_counts if rec.track == "ORIGINAL_MODEL" else ai_counts
        target.setdefault(rec.error_category.value, []).append(f"{rec.jd_id} ({rec.skill})")

    orig_patterns = [
        f"{cat}: {len(examples)} occurrences (e.g., {', '.join(examples[:3])})"
        for cat, examples in sorted(orig_counts.items(), key=lambda x: len(x[1]), reverse=True)
    ]
    ai_patterns = [
        f"{cat}: {len(examples)} occurrences (e.g., {', '.join(examples[:3])})"
        for cat, examples in sorted(ai_counts.items(), key=lambda x: len(x[1]), reverse=True)
    ]

    reqs = 0
    toks = 0
    # Optional LLM enrichment on summarized patterns when LLM is configured
    if llm is not None and records:
        try:
            system_prompt = load_prompt("failure_analyst.md")
            sample_payload = {
                "original_model_summary": orig_patterns,
                "ai_agent_summary": ai_patterns,
                "sample_records": [r.model_dump() for r in records[:30]],
            }
            llm_report, reqs, toks = invoke_structured_with_repair(
                llm=llm,
                schema=FailureAnalysisReport,
                system_prompt=system_prompt,
                user_prompt=(
                    "Synthesize high-level patterns for original_model_patterns and ai_agent_patterns "
                    "based ONLY on these observed records. Keep failure_records empty (deterministic records are preserved).\n\n"
                    + json.dumps(sample_payload, indent=2)
                ),
                max_repairs=max_repairs,
            )
            if llm_report.original_model_patterns:
                orig_patterns = llm_report.original_model_patterns
            if llm_report.ai_agent_patterns:
                ai_patterns = llm_report.ai_agent_patterns
        except Exception:
            pass

    return (
        FailureAnalysisReport(
            original_model_patterns=orig_patterns,
            ai_agent_patterns=ai_patterns,
            failure_records=records,
        ),
        reqs,
        toks,
    )
