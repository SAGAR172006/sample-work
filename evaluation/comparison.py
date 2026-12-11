"""Human vs AI comparison, 4x4 confusion matrix, and agent-vs-human extraction metrics."""

from __future__ import annotations

from typing import Dict, List, Set, Tuple

from evaluation.classifier import build_decisions_for_jd
from evaluation.metrics import compute_aggregate_metrics
from schemas.evaluation import (
    AggregateMetrics,
    AgreementMetrics,
    EvaluationTrack,
    JobDescriptionRecord,
    SkillCategory,
    SkillDecision,
    SkillImportance,
)

CATEGORY_ORDER = ["TP", "FP", "FN", "TN"]

# With a shared fixed prediction set P:
# Predicted items can ONLY be TP or FP; unpredicted items can ONLY be FN or TN.
IMPOSSIBLE_TRANSITIONS = {
    ("TP", "FN"),
    ("FN", "TP"),
    ("TP", "TN"),
    ("TN", "TP"),
    ("FP", "TN"),
    ("TN", "FP"),
    ("FP", "FN"),
    ("FN", "FP"),
}


def compare_human_and_ai_categories(
    human_by_jd: Dict[str, List[SkillDecision]],
    ai_by_jd: Dict[str, List[SkillDecision]],
) -> Tuple[AgreementMetrics, List[Dict]]:
    """Compare human-assigned and AI-assigned 4-category labels across shared JDs."""
    matrix: Dict[str, Dict[str, int]] = {
        h_cat: {a_cat: 0 for a_cat in CATEGORY_ORDER}
        for h_cat in CATEGORY_ORDER
    }

    total_pairs = 0
    exact_matches = 0
    non_tn_pairs = 0
    non_tn_matches = 0
    impossible_found: List[str] = []
    comparison_rows: List[Dict] = []

    shared_jds = sorted(set(human_by_jd.keys()) & set(ai_by_jd.keys()))
    for jd_id in shared_jds:
        h_map = {d.skill_key: d for d in human_by_jd[jd_id]}
        a_map = {d.skill_key: d for d in ai_by_jd[jd_id]}
        all_skills = sorted(set(h_map.keys()) | set(a_map.keys()))

        for skill in all_skills:
            h_dec = h_map.get(skill)
            a_dec = a_map.get(skill)
            if h_dec is None or a_dec is None:
                impossible_found.append(f"{jd_id}:{skill} missing in {'AI' if a_dec is None else 'Human'} set")
                continue

            h_cat = h_dec.category.value
            a_cat = a_dec.category.value
            matrix[h_cat][a_cat] += 1
            total_pairs += 1

            is_match = h_cat == a_cat
            if is_match:
                exact_matches += 1

            if not (h_cat == "TN" and a_cat == "TN"):
                non_tn_pairs += 1
                if is_match:
                    non_tn_matches += 1

            if (h_cat, a_cat) in IMPOSSIBLE_TRANSITIONS:
                impossible_found.append(f"{jd_id}:{skill} invalid transition {h_cat}->{a_cat}")

            comparison_rows.append(
                {
                    "jd_id": jd_id,
                    "skill": skill,
                    "raw_predicted_tag": h_dec.raw_predicted_tag or a_dec.raw_predicted_tag or "",
                    "is_oov": h_dec.is_oov or a_dec.is_oov,
                    "human_category": h_cat,
                    "ai_category": a_cat,
                    "human_importance": h_dec.importance.value,
                    "ai_importance": a_dec.importance.value,
                    "match": is_match,
                    "human_evidence": h_dec.evidence,
                    "ai_evidence": a_dec.evidence,
                    "evidence": a_dec.evidence or h_dec.evidence,
                }
            )

    four_cat_agree = (exact_matches / total_pairs) if total_pairs > 0 else None
    non_tn_agree = (non_tn_matches / non_tn_pairs) if non_tn_pairs > 0 else None

    agreement = AgreementMetrics(
        evaluated_jds=len(shared_jds),
        total_pairs=total_pairs,
        exact_category_matches=exact_matches,
        four_category_agreement=four_cat_agree,
        non_tn_pairs=non_tn_pairs,
        non_tn_matches=non_tn_matches,
        non_tn_agreement=non_tn_agree,
        confusion_matrix=matrix,
        impossible_transitions=impossible_found,
    )
    return agreement, comparison_rows


def compute_agent_vs_human_metrics(
    jds: List[JobDescriptionRecord],
    canonical_universe: Set[str],
    human_by_jd: Dict[str, List[SkillDecision]],
    ai_by_jd: Dict[str, List[SkillDecision]],
) -> AggregateMetrics:
    """Evaluate our multi-agent AI extraction (A) against human ground truth (H).

    Agent_TP = A & H, Agent_FP = A - H, Agent_FN = H - A, Agent_TN = U - (A | H).
    """
    agent_decisions_by_jd: Dict[str, List[SkillDecision]] = {}
    jd_lookup = {j.jd_id: j for j in jds}

    for jd_id in sorted(set(human_by_jd.keys()) & set(ai_by_jd.keys())):
        h_relevant: Dict[str, SkillImportance] = {
            d.skill_key: d.importance
            for d in human_by_jd[jd_id]
            if d.category in (SkillCategory.TP, SkillCategory.FN) and d.skill_key in canonical_universe
        }
        a_relevant: Set[str] = {
            d.skill_key
            for d in ai_by_jd[jd_id]
            if d.category in (SkillCategory.TP, SkillCategory.FN) and d.skill_key in canonical_universe
        }
        # Treat A as the prediction set and H as ground-truth relevant set
        synthetic_jd = JobDescriptionRecord(
            jd_id=jd_id,
            title=jd_lookup[jd_id].title if jd_id in jd_lookup else "",
            company=jd_lookup[jd_id].company if jd_id in jd_lookup else "",
            description=jd_lookup[jd_id].description if jd_id in jd_lookup else "",
            predicted_keys=sorted(a_relevant),
        )
        agent_decisions_by_jd[jd_id] = build_decisions_for_jd(
            jd=synthetic_jd,
            canonical_universe=canonical_universe,
            relevant_importance=h_relevant,
        )

    agg, _ = compute_aggregate_metrics(EvaluationTrack.AI_AGENT_VS_HUMAN.value, agent_decisions_by_jd)
    return agg
