"""Deterministic evaluation metrics (per-JD and micro-averaged global)."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from schemas.evaluation import (
    AggregateMetrics,
    JDEvaluationSummary,
    SkillCategory,
    SkillDecision,
    SkillImportance,
)


def _safe_div(num: int, den: int, name: str, notes: List[str]) -> Optional[float]:
    if den == 0:
        notes.append(f"{name} undefined (denominator=0).")
        return None
    return num / den


def compute_jd_summary(
    jd_id: str,
    decisions: List[SkillDecision],
) -> JDEvaluationSummary:
    """Compute per-JD counts and metrics from a complete JD decision list."""
    tp = sum(1 for d in decisions if d.category == SkillCategory.TP)
    fp = sum(1 for d in decisions if d.category == SkillCategory.FP)
    fn = sum(1 for d in decisions if d.category == SkillCategory.FN)
    tn = sum(1 for d in decisions if d.category == SkillCategory.TN)
    total = tp + fp + fn + tn

    req_decisions = [d for d in decisions if d.category in (SkillCategory.TP, SkillCategory.FN) and d.importance == SkillImportance.REQUIRED]
    pref_decisions = [d for d in decisions if d.category in (SkillCategory.TP, SkillCategory.FN) and d.importance == SkillImportance.PREFERRED]

    req_matched = sum(1 for d in req_decisions if d.category == SkillCategory.TP)
    pref_matched = sum(1 for d in pref_decisions if d.category == SkillCategory.TP)

    notes: List[str] = []
    precision = _safe_div(tp, tp + fp, "Precision", notes)
    recall = _safe_div(tp, tp + fn, "Recall", notes)
    miss_rate = _safe_div(fn, tp + fn, "Miss Rate", notes)
    f1 = _safe_div(2 * tp, 2 * tp + fp + fn, "F1", notes)
    accuracy = _safe_div(tp + tn, total, "Accuracy", notes)

    return JDEvaluationSummary(
        jd_id=jd_id,
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        precision=precision,
        recall=recall,
        miss_rate=miss_rate,
        f1=f1,
        accuracy=accuracy,
        exact_match=(fp == 0 and fn == 0),
        required_total=len(req_decisions),
        required_matched=req_matched,
        preferred_total=len(pref_decisions),
        preferred_matched=pref_matched,
    )


def compute_aggregate_metrics(
    track: str,
    decisions_by_jd: Dict[str, List[SkillDecision]],
) -> Tuple[AggregateMetrics, List[JDEvaluationSummary]]:
    """Compute micro-averaged global metrics and per-JD summaries."""
    jd_summaries: List[JDEvaluationSummary] = []
    tp = fp = fn = tn = 0
    exact_matches = 0
    req_total = req_matched = 0
    pref_total = pref_matched = 0

    for jd_id in sorted(decisions_by_jd.keys()):
        summary = compute_jd_summary(jd_id, decisions_by_jd[jd_id])
        jd_summaries.append(summary)
        tp += summary.tp
        fp += summary.fp
        fn += summary.fn
        tn += summary.tn
        if summary.exact_match:
            exact_matches += 1
        req_total += summary.required_total
        req_matched += summary.required_matched
        pref_total += summary.preferred_total
        pref_matched += summary.preferred_matched

    evaluated_jds = len(jd_summaries)
    total_items = tp + fp + fn + tn
    notes: List[str] = []

    precision = _safe_div(tp, tp + fp, "Precision", notes)
    recall = _safe_div(tp, tp + fn, "Recall", notes)
    miss_rate = _safe_div(fn, tp + fn, "Miss Rate", notes)
    f1 = _safe_div(2 * tp, 2 * tp + fp + fn, "F1", notes)
    accuracy = _safe_div(tp + tn, total_items, "Accuracy", notes)
    exact_match_rate = _safe_div(exact_matches, evaluated_jds, "Exact JD Match Rate", notes)
    required_recall = _safe_div(req_matched, req_total, "Required-Skill Recall", notes)
    preferred_recall = _safe_div(pref_matched, pref_total, "Preferred-Skill Recall", notes)

    agg = AggregateMetrics(
        track=track,
        evaluated_jds=evaluated_jds,
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        total_items=total_items,
        precision=precision,
        recall=recall,
        miss_rate=miss_rate,
        f1=f1,
        accuracy=accuracy,
        exact_match_count=exact_matches,
        exact_match_rate=exact_match_rate,
        required_recall=required_recall,
        preferred_recall=preferred_recall,
        required_total=req_total,
        required_matched=req_matched,
        preferred_total=pref_total,
        preferred_matched=pref_matched,
        undefined_notes=notes,
    )
    return agg, jd_summaries
