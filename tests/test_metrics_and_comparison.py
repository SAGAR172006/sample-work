"""Tests for deterministic classifier, metrics, division-by-zero, confusion matrix, and baseline."""

import pytest

from evaluation.baseline import extract_skills_rule_based
from evaluation.classifier import build_decisions_for_jd, classify_jd_sets
from evaluation.comparison import compare_human_and_ai_categories, compute_agent_vs_human_metrics
from evaluation.metrics import compute_aggregate_metrics, compute_jd_summary
from rag.knowledge_base import SkillKnowledgeBase
from rag.normalization import SkillNormalizer
from schemas.evaluation import JobDescriptionRecord, SkillCategory, SkillImportance


def test_deterministic_set_classification_and_oov_fp():
    universe = {"Python", "SQL", "Docker", "Java", "JavaScript"}
    predicted = {"Python", "Docker", "Leadership"}  # Leadership is OOV
    relevant = {"Python", "SQL"}

    buckets = classify_jd_sets(universe, predicted, relevant)
    assert buckets[SkillCategory.TP] == {"Python"}
    assert buckets[SkillCategory.FP] == {"Docker", "Leadership"}
    assert buckets[SkillCategory.FN] == {"SQL"}
    assert buckets[SkillCategory.TN] == {"Java", "JavaScript"}


def test_metrics_and_required_preferred_recall():
    universe = {"Python", "SQL", "Docker", "Git"}
    jd = JobDescriptionRecord(
        jd_id="JD001",
        title="Backend",
        company="Test",
        description="Use Python and SQL. Docker is a plus.",
        predicted_keys=["Python", "Git"],
    )
    decisions = build_decisions_for_jd(
        jd=jd,
        canonical_universe=universe,
        relevant_importance={
            "Python": SkillImportance.REQUIRED,
            "SQL": SkillImportance.REQUIRED,
            "Docker": SkillImportance.PREFERRED,
        },
    )
    summary = compute_jd_summary("JD001", decisions)
    assert (summary.tp, summary.fp, summary.fn, summary.tn) == (1, 1, 2, 0)
    assert summary.precision == pytest.approx(0.5)
    assert summary.recall == pytest.approx(1 / 3)
    assert summary.miss_rate == pytest.approx(2 / 3)
    assert summary.f1 == pytest.approx(2 * 1 / (2 + 1 + 2))
    assert summary.required_total == 2
    assert summary.required_matched == 1
    assert summary.preferred_total == 1
    assert summary.preferred_matched == 0

    agg, _ = compute_aggregate_metrics("original_model_vs_human", {"JD001": decisions})
    assert agg.required_recall == pytest.approx(0.5)
    assert agg.preferred_recall == pytest.approx(0.0)


def test_division_by_zero_handling():
    # Empty predictions and empty relevant -> TP=FP=FN=0
    decisions = build_decisions_for_jd(
        jd=JobDescriptionRecord(jd_id="JD_EMPTY", title="T", company="C", description="D", predicted_keys=[]),
        canonical_universe={"Python", "SQL"},
        relevant_importance={},
    )
    agg, _ = compute_aggregate_metrics("test", {"JD_EMPTY": decisions})
    assert agg.precision is None
    assert agg.recall is None
    assert agg.miss_rate is None
    assert agg.f1 is None
    assert agg.accuracy == pytest.approx(1.0)
    assert len(agg.undefined_notes) >= 4


def test_confusion_matrix_and_impossible_transition_check():
    universe = {"Python", "SQL", "Docker", "Java"}
    jd = JobDescriptionRecord(
        jd_id="JD1",
        title="Dev",
        company="C",
        description="Python and SQL.",
        predicted_keys=["Python", "Docker", "Leadership"],
    )
    human_decs = build_decisions_for_jd(
        jd, universe, {"Python": SkillImportance.REQUIRED, "SQL": SkillImportance.REQUIRED}
    )
    ai_decs = build_decisions_for_jd(
        jd, universe, {"Python": SkillImportance.REQUIRED, "Docker": SkillImportance.REQUIRED}
    )

    agreement, rows = compare_human_and_ai_categories({"JD1": human_decs}, {"JD1": ai_decs})
    assert agreement.impossible_transitions == []
    # Python: H=TP, AI=TP; Docker: H=FP, AI=TP; Leadership: H=FP, AI=FP; SQL: H=FN, AI=TN; Java: H=TN, AI=TN
    assert agreement.confusion_matrix["TP"]["TP"] == 1
    assert agreement.confusion_matrix["FP"]["TP"] == 1
    assert agreement.confusion_matrix["FP"]["FP"] == 1
    assert agreement.confusion_matrix["FN"]["TN"] == 1
    assert agreement.confusion_matrix["TN"]["TN"] == 1
    assert agreement.non_tn_pairs == 4
    assert agreement.non_tn_matches == 2
    assert agreement.non_tn_agreement == pytest.approx(0.5)

    agent_agg = compute_agent_vs_human_metrics([jd], universe, {"JD1": human_decs}, {"JD1": ai_decs})
    # A={Python, Docker}, H={Python, SQL} -> TP=1, FP=1, FN=1, TN=1
    assert (agent_agg.tp, agent_agg.fp, agent_agg.fn, agent_agg.tn) == (1, 1, 1, 1)


def test_rule_based_handles_required_preferred_and_negation():
    kb = SkillKnowledgeBase(["Python", "SQL", "Docker", "Java", "JavaScript"])
    jd = JobDescriptionRecord(
        jd_id="JD_NEG",
        title="Backend",
        company="Test",
        description=(
            "Required: Python and Java. "
            "Docker is a plus, not a must. "
            "JavaScript is not required or expected."
        ),
    )
    _, rel_imp, _ = extract_skills_rule_based(jd, kb)
    assert rel_imp["Python"] == SkillImportance.REQUIRED
    assert rel_imp["Java"] == SkillImportance.REQUIRED
    assert rel_imp["Docker"] == SkillImportance.PREFERRED
    assert "JavaScript" not in rel_imp
