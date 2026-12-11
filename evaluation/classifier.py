"""Deterministic set-based 4-category skill classifier."""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Set

from schemas.evaluation import (
    JobDescriptionRecord,
    SkillCategory,
    SkillDecision,
    SkillImportance,
)


def classify_jd_sets(
    canonical_universe: Set[str],
    predicted_keys: Set[str],
    relevant_canonical: Set[str],
) -> Dict[SkillCategory, Set[str]]:
    """Compute TP, FP, FN, TN using deterministic set algebra.

    - U = canonical_universe
    - P = predicted_keys (canonical predictions + distinct OOV raw tags)
    - R = relevant_canonical (must be subset of U)
    """
    invalid_relevant = relevant_canonical - canonical_universe
    if invalid_relevant:
        raise ValueError(f"Relevant skills outside canonical universe: {sorted(invalid_relevant)}")

    tp = predicted_keys & relevant_canonical
    fp = predicted_keys - relevant_canonical
    fn = relevant_canonical - predicted_keys
    tn = canonical_universe - (predicted_keys | relevant_canonical)

    return {
        SkillCategory.TP: tp,
        SkillCategory.FP: fp,
        SkillCategory.FN: fn,
        SkillCategory.TN: tn,
    }


def build_decisions_for_jd(
    jd: JobDescriptionRecord,
    canonical_universe: Iterable[str],
    relevant_importance: Dict[str, SkillImportance],
    evidence_map: Optional[Dict[str, str]] = None,
    notes_map: Optional[Dict[str, str]] = None,
) -> List[SkillDecision]:
    """Build complete per-skill SkillDecision rows for one JD from relevant skills."""
    universe_set = set(canonical_universe)
    predicted_set = set(jd.predicted_keys)
    relevant_set = set(relevant_importance.keys())

    buckets = classify_jd_sets(universe_set, predicted_set, relevant_set)

    raw_tag_by_key: Dict[str, str] = {}
    oov_set = set(jd.oov_tags)
    for nt in jd.normalized_tags:
        key = nt.canonical_skill if nt.is_canonical and nt.canonical_skill else nt.raw_tag
        if key not in raw_tag_by_key:
            raw_tag_by_key[key] = nt.raw_tag

    decisions: List[SkillDecision] = []
    evidence_map = evidence_map or {}
    notes_map = notes_map or {}

    for category in (SkillCategory.TP, SkillCategory.FP, SkillCategory.FN, SkillCategory.TN):
        for skill_key in sorted(buckets[category]):
            is_oov = skill_key in oov_set or (skill_key not in universe_set)
            imp = relevant_importance.get(skill_key, SkillImportance.NONE)
            if category in (SkillCategory.FP, SkillCategory.TN):
                imp = SkillImportance.NONE
            decisions.append(
                SkillDecision(
                    jd_id=jd.jd_id,
                    skill_key=skill_key,
                    raw_predicted_tag=raw_tag_by_key.get(skill_key),
                    is_oov=is_oov,
                    category=category,
                    importance=imp,
                    evidence=evidence_map.get(skill_key, ""),
                    notes=notes_map.get(skill_key, ""),
                    reviewed=True,
                )
            )

    return decisions
