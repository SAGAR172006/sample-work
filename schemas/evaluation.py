"""Pydantic schemas for datasets, normalization, human/AI labels, metrics, and comparisons."""

from enum import Enum
from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class SkillCategory(str, Enum):
    TP = "TP"
    FP = "FP"
    FN = "FN"
    TN = "TN"


class SkillImportance(str, Enum):
    REQUIRED = "REQUIRED"
    PREFERRED = "PREFERRED"
    NONE = "NONE"


class EvaluationTrack(str, Enum):
    ORIGINAL_MODEL_VS_HUMAN = "original_model_vs_human"
    AI_AGENT_VS_HUMAN = "ai_agent_vs_human"
    ORIGINAL_MODEL_VS_AI = "original_model_vs_ai"


class NormalizedTag(BaseModel):
    raw_tag: str
    canonical_skill: Optional[str] = None
    is_canonical: bool = False
    is_oov: bool = False
    normalization_method: str = "exact"  # exact | synonym | spelling | oov | ambiguous_oov
    ambiguous_candidate: Optional[str] = None
    ambiguous_reason: Optional[str] = None


class JobDescriptionRecord(BaseModel):
    jd_id: str
    title: str
    company: str
    description: str
    raw_model_tags: List[str] = Field(default_factory=list)
    normalized_tags: List[NormalizedTag] = Field(default_factory=list)
    predicted_keys: List[str] = Field(default_factory=list)  # canonical names + distinct raw OOV tags
    duplicate_tags_removed: List[str] = Field(default_factory=list)
    oov_tags: List[str] = Field(default_factory=list)
    ambiguous_tags: List[NormalizedTag] = Field(default_factory=list)


class DatasetValidationResult(BaseModel):
    is_valid: bool
    errors: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    jd_count: int = 0
    skill_count: int = 0
    dataset_hash: str = ""
    jd_encoding: str = "utf-8"
    skill_encoding: str = "utf-8"
    oov_tag_count: int = 0
    duplicate_tag_count: int = 0
    synonym_normalized_count: int = 0
    ambiguous_tag_count: int = 0


class SkillDecision(BaseModel):
    jd_id: str
    skill_key: str  # canonical skill name or raw OOV tag
    raw_predicted_tag: Optional[str] = None
    is_oov: bool = False
    category: SkillCategory
    importance: SkillImportance = SkillImportance.NONE
    evidence: str = ""
    notes: str = ""
    reviewed: bool = True


class JDEvaluationSummary(BaseModel):
    jd_id: str
    tp: int
    fp: int
    fn: int
    tn: int
    precision: Optional[float] = None
    recall: Optional[float] = None
    miss_rate: Optional[float] = None
    f1: Optional[float] = None
    accuracy: Optional[float] = None
    exact_match: bool = False
    required_total: int = 0
    required_matched: int = 0
    preferred_total: int = 0
    preferred_matched: int = 0


class AggregateMetrics(BaseModel):
    track: str
    evaluated_jds: int
    tp: int
    fp: int
    fn: int
    tn: int
    total_items: int
    precision: Optional[float] = None
    recall: Optional[float] = None
    miss_rate: Optional[float] = None
    f1: Optional[float] = None
    accuracy: Optional[float] = None
    exact_match_count: int = 0
    exact_match_rate: Optional[float] = None
    required_recall: Optional[float] = None
    preferred_recall: Optional[float] = None
    required_total: int = 0
    required_matched: int = 0
    preferred_total: int = 0
    preferred_matched: int = 0
    undefined_notes: List[str] = Field(default_factory=list)


class AgreementMetrics(BaseModel):
    evaluated_jds: int
    total_pairs: int
    exact_category_matches: int
    four_category_agreement: Optional[float] = None
    non_tn_pairs: int
    non_tn_matches: int
    non_tn_agreement: Optional[float] = None
    confusion_matrix: Dict[str, Dict[str, int]] = Field(default_factory=dict)
    impossible_transitions: List[str] = Field(default_factory=list)
