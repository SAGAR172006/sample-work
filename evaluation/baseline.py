"""Rule-based and single-LLM lightweight evaluation approaches for comparative benchmarking."""

from __future__ import annotations

import json
import re
import time
from typing import Any, Dict, List, Optional, Set, Tuple

from agents.llm_factory import invoke_structured_with_repair, load_prompt
from agents.verifier import verify_evidence_in_description
from evaluation.classifier import build_decisions_for_jd
from rag.knowledge_base import SkillKnowledgeBase
from rag.retriever import HybridSkillRetriever, _boundary_pattern
from schemas.agent_outputs import ExtractorOutput
from schemas.evaluation import JobDescriptionRecord, SkillDecision, SkillImportance


PREFERRED_CUES = (
    "nice to have",
    "bonus",
    "a plus",
    "not a must",
    "optional",
    "preferred",
)

NEGATION_TEMPLATES = (
    r"not required",
    r"not expected",
    r"unnecessary",
    r"no need for",
    r"without requiring",
)


def _infer_importance_from_sentence(sentence: str) -> Optional[SkillImportance]:
    low = sentence.lower()
    for neg in NEGATION_TEMPLATES:
        if re.search(neg, low):
            return None
    for cue in PREFERRED_CUES:
        if cue in low:
            return SkillImportance.PREFERRED
    return SkillImportance.REQUIRED


def extract_skills_rule_based(
    jd: JobDescriptionRecord,
    kb: SkillKnowledgeBase,
) -> Tuple[List[Dict[str, str]], Dict[str, SkillImportance], Dict[str, str]]:
    """Deterministic rule-based baseline: exact + synonym sentence scan with negation/optional cues."""
    sentences = re.split(r"(?<=[.!?])\s+|\n+", jd.description)
    relevant_imp: Dict[str, SkillImportance] = {}
    evidence_map: Dict[str, str] = {}
    extracted: List[Dict[str, str]] = []

    alias_to_canon: Dict[str, str] = {
        k: v for k, v in kb.synonym_config.get("canonical_synonyms", {}).items() if v in kb.record_map
    }

    for sent in sentences:
        sent_clean = sent.strip()
        if not sent_clean:
            continue
        imp = _infer_importance_from_sentence(sent_clean)

        matched_skills: Set[str] = set()
        for skill in kb.canonical_skills:
            if skill == "R":
                if re.search(r"(?<![A-Za-z0-9_])R(?![A-Za-z0-9_])", sent_clean):
                    matched_skills.add(skill)
            elif _boundary_pattern(skill).search(sent_clean):
                matched_skills.add(skill)

        for alias, target in alias_to_canon.items():
            if _boundary_pattern(alias).search(sent_clean):
                matched_skills.add(target)

        for skill in matched_skills:
            if imp is None:
                # Explicitly negated in this sentence; remove if previously added unless elsewhere required
                continue
            prev = relevant_imp.get(skill)
            if prev is None or (prev == SkillImportance.PREFERRED and imp == SkillImportance.REQUIRED):
                relevant_imp[skill] = imp
                evidence_map[skill] = sent_clean

    for skill in kb.canonical_skills:
        if skill in relevant_imp:
            extracted.append(
                {
                    "skill": skill,
                    "importance": relevant_imp[skill].value,
                    "evidence": evidence_map[skill],
                    "reason": "Rule-based lexical/synonym sentence match",
                }
            )
    return extracted, relevant_imp, evidence_map


def run_single_llm_extraction(
    llm: Any,
    jd: JobDescriptionRecord,
    canonical_skills: List[str],
    policy_summary: str,
    retriever: Optional[HybridSkillRetriever] = None,
    max_repairs: int = 2,
) -> Tuple[List[Dict[str, str]], Dict[str, SkillImportance], Dict[str, str], int, int]:
    """Single-pass LLM extraction (with or without RAG retrieval)."""
    system_prompt = load_prompt("extractor.md")
    payload: Dict[str, Any] = {
        "jd_id": jd.jd_id,
        "title": jd.title,
        "company": jd.company,
        "job_description_untrusted_text": jd.description,
        "approved_canonical_vocabulary": canonical_skills,
        "evaluation_policy_rules": policy_summary,
    }
    if retriever is not None:
        ret = retriever.retrieve(jd.description)
        payload["retrieval_hints"] = {
            "exact_keyword_hits": ret.exact_matches,
            "synonym_hits": ret.synonym_matches,
            "ambiguous_mentions": ret.ambiguous_mentions,
            "candidate_skill_records": [r.model_dump() for r in ret.candidate_records],
        }

    out, reqs, toks = invoke_structured_with_repair(
        llm=llm,
        schema=ExtractorOutput,
        system_prompt=system_prompt,
        user_prompt=json.dumps(payload, indent=2),
        max_repairs=max_repairs,
    )
    canon_lower = {s.lower(): s for s in canonical_skills}
    relevant_imp: Dict[str, SkillImportance] = {}
    evidence_map: Dict[str, str] = {}
    extracted: List[Dict[str, str]] = []

    for item in out.expected_skills:
        canon = canon_lower.get(item.skill.strip().lower())
        if not canon:
            continue
        if not verify_evidence_in_description(item.evidence, jd.description):
            continue
        imp = (
            SkillImportance.PREFERRED
            if item.importance.upper().strip() == "PREFERRED"
            else SkillImportance.REQUIRED
        )
        relevant_imp[canon] = imp
        evidence_map[canon] = item.evidence.strip()

    for skill in canonical_skills:
        if skill in relevant_imp:
            extracted.append(
                {
                    "skill": skill,
                    "importance": relevant_imp[skill].value,
                    "evidence": evidence_map[skill],
                    "reason": "Single LLM extraction",
                }
            )
    return extracted, relevant_imp, evidence_map, reqs, toks


def run_rule_based_over_dataset(
    jds: List[JobDescriptionRecord],
    kb: SkillKnowledgeBase,
) -> Tuple[Dict[str, List[SkillDecision]], float]:
    """Execute rule-based baseline over all JDs and return decisions + elapsed seconds."""
    t0 = time.perf_counter()
    canon_set = set(kb.canonical_skills)
    decisions_by_jd: Dict[str, List[SkillDecision]] = {}
    for jd in jds:
        _, rel_imp, ev_map = extract_skills_rule_based(jd, kb)
        decisions_by_jd[jd.jd_id] = build_decisions_for_jd(
            jd=jd,
            canonical_universe=canon_set,
            relevant_importance=rel_imp,
            evidence_map=ev_map,
        )
    elapsed = time.perf_counter() - t0
    return decisions_by_jd, elapsed
