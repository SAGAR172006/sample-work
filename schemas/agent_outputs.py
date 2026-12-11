"""Pydantic schemas for LangGraph multi-agent structured outputs and failure/improvement records."""

from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field


class VerificationVerdict(str, Enum):
    ACCEPTED = "ACCEPTED"
    REJECTED = "REJECTED"
    ADDED = "ADDED"
    REQUIRES_REVIEW = "REQUIRES_REVIEW"


class ErrorCategory(str, Enum):
    SYNONYM_OR_ABBREVIATION_MISUNDERSTANDING = "SYNONYM_OR_ABBREVIATION_MISUNDERSTANDING"
    REQUIRED_SKILL_OMISSION = "REQUIRED_SKILL_OMISSION"
    PREFERRED_SKILL_OMISSION = "PREFERRED_SKILL_OMISSION"
    UNSUPPORTED_SKILL_HALLUCINATION = "UNSUPPORTED_SKILL_HALLUCINATION"
    NEGATION_OR_CONTEXT_MISUNDERSTANDING = "NEGATION_OR_CONTEXT_MISUNDERSTANDING"
    INVALID_VOCABULARY = "INVALID_VOCABULARY"
    RETRIEVAL_FAILURE = "RETRIEVAL_FAILURE"
    OVERLAPPING_SKILL_NAME_CONFUSION = "OVERLAPPING_SKILL_NAME_CONFUSION"
    AGENT_DISAGREEMENT = "AGENT_DISAGREEMENT"
    HUMAN_LABELING_AMBIGUITY = "HUMAN_LABELING_AMBIGUITY"
    DETERMINISTIC_IMPLEMENTATION_ERROR = "DETERMINISTIC_IMPLEMENTATION_ERROR"
    OTHER_OR_UNKNOWN = "OTHER_OR_UNKNOWN"


class ExtractedSkillItem(BaseModel):
    skill: str = Field(..., description="Canonical skill name from approved vocabulary.")
    importance: str = Field(..., description="REQUIRED or PREFERRED.")
    evidence: str = Field(..., description="Exact verbatim substring from the job description.")
    reason: str = Field(..., description="Concise justification grounded in the JD.")
    confidence: float = Field(default=0.8, ge=0.0, le=1.0, description="Self-reported model estimate.")


class AmbiguousCase(BaseModel):
    mention: str = Field(..., description="Ambiguous phrase or skill mention in JD.")
    candidate_skills: List[str] = Field(default_factory=list)
    reason: str = Field(..., description="Why the mention is ambiguous.")


class ExtractorOutput(BaseModel):
    jd_id: str
    expected_skills: List[ExtractedSkillItem] = Field(default_factory=list)
    ambiguous_cases: List[AmbiguousCase] = Field(default_factory=list)


class VerifiedSkillDecision(BaseModel):
    skill: str
    verdict: VerificationVerdict
    importance: str = "REQUIRED"
    evidence: str = ""
    reason: str = ""
    evidence_verified_in_jd: bool = False
    in_approved_vocabulary: bool = False


class VerifierOutput(BaseModel):
    jd_id: str
    independent_candidates: List[ExtractedSkillItem] = Field(default_factory=list)
    verified_decisions: List[VerifiedSkillDecision] = Field(default_factory=list)
    ambiguous_cases: List[AmbiguousCase] = Field(default_factory=list)
    requires_reconciliation: bool = False
    disagreement_notes: List[str] = Field(default_factory=list)


class FailureRecord(BaseModel):
    jd_id: str
    skill: str
    track: str  # "ORIGINAL_MODEL" or "MULTI_AGENT_AI"
    human_category: str
    model_or_ai_category: str
    error_category: ErrorCategory
    secondary_category: Optional[ErrorCategory] = None
    evidence: str = ""
    suspected_root_cause: str
    cause_status: str = "HYPOTHESIS"  # DEMONSTRATED or HYPOTHESIS
    recommended_fix: str
    validation_method: str


class FailureAnalysisReport(BaseModel):
    original_model_patterns: List[str] = Field(default_factory=list)
    ai_agent_patterns: List[str] = Field(default_factory=list)
    failure_records: List[FailureRecord] = Field(default_factory=list)


class ImprovementProposal(BaseModel):
    proposal_id: str
    title: str
    target_component: str  # prompts | retrieval | synonyms | validation | context_handling | verification
    priority: str = "HIGH"
    rationale: str
    proposed_change: str
    regression_tests: List[str] = Field(default_factory=list)
    success_criteria: str
    status: str = "PENDING_APPROVAL"  # PENDING_APPROVAL | APPROVED | REJECTED


class ImprovementPlan(BaseModel):
    summary: str
    proposals: List[ImprovementProposal] = Field(default_factory=list)
