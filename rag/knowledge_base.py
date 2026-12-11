"""Skill Knowledge Base builder combining canonical skills, synonyms, distinctions, and policy rules."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional

from pydantic import BaseModel, Field

from rag.normalization import load_synonym_config


POLICY_PATH = Path(__file__).resolve().parent.parent / "config" / "evaluation_policy.md"


class SkillKnowledgeRecord(BaseModel):
    canonical_skill: str
    aliases: List[str] = Field(default_factory=list)
    definition: str = ""
    not_equivalent_to: List[str] = Field(default_factory=list)
    source: str = "skill-list.csv"

    def to_document_text(self) -> str:
        alias_str = ", ".join(self.aliases) if self.aliases else "None"
        dist_str = ", ".join(self.not_equivalent_to) if self.not_equivalent_to else "None"
        return (
            f"Canonical Skill: {self.canonical_skill}\n"
            f"Aliases: {alias_str}\n"
            f"Definition: {self.definition}\n"
            f"Not Equivalent To: {dist_str}\n"
            f"Source: {self.source}"
        )


class SkillKnowledgeBase:
    """In-memory and version-hashed knowledge base for RAG grounding."""

    def __init__(
        self,
        canonical_skills: List[str],
        synonym_config: Optional[Dict] = None,
        policy_text: Optional[str] = None,
        kb_version: str = "1.0.0",
    ):
        self.canonical_skills = list(canonical_skills)
        self.synonym_config = synonym_config or load_synonym_config()
        self.policy_text = policy_text or self._load_policy_text()
        self.kb_version = kb_version
        self.records: List[SkillKnowledgeRecord] = self._build_records()
        self.record_map: Dict[str, SkillKnowledgeRecord] = {
            r.canonical_skill: r for r in self.records
        }
        self.kb_hash: str = self._compute_kb_hash()

    @staticmethod
    def _load_policy_text() -> str:
        if POLICY_PATH.exists():
            return POLICY_PATH.read_text(encoding="utf-8")
        return ""

    def _build_records(self) -> List[SkillKnowledgeRecord]:
        aliases_by_skill: Dict[str, List[str]] = {s: [] for s in self.canonical_skills}
        for alias, target in self.synonym_config.get("canonical_synonyms", {}).items():
            if target in aliases_by_skill:
                aliases_by_skill[target].append(alias)

        definitions = self.synonym_config.get("skill_definitions", {})
        not_equiv = self.synonym_config.get("not_equivalent", {})

        records: List[SkillKnowledgeRecord] = []
        for skill in self.canonical_skills:
            records.append(
                SkillKnowledgeRecord(
                    canonical_skill=skill,
                    aliases=sorted(set(aliases_by_skill.get(skill, []))),
                    definition=definitions.get(
                        skill, f"Approved canonical skill '{skill}' from skill-list.csv."
                    ),
                    not_equivalent_to=list(not_equiv.get(skill, [])),
                    source="skill-list.csv",
                )
            )
        return records

    def _compute_kb_hash(self) -> str:
        payload = json.dumps(
            {
                "kb_version": self.kb_version,
                "skills": self.canonical_skills,
                "synonyms": self.synonym_config,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
