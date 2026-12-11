"""Tests for LangGraph multi-agent workflow, isolation, evidence guardrails, repair, and failure handling."""

import json
from typing import Any, List

from langchain_core.messages import AIMessage

from agents.extractor import build_extractor_prompt
from agents.verifier import build_verifier_prompt
from rag.knowledge_base import SkillKnowledgeBase
from rag.retriever import HybridSkillRetriever
from schemas.evaluation import JobDescriptionRecord
from storage.repositories import SkillAuditRepository
from workflow.graph import build_skill_eval_graph
from workflow.worker import run_evaluation_job


class SequencedMockLLM:
    """Deterministic mock LLM returning queued raw AIMessage JSON payloads."""

    def __init__(self, responses: List[str]):
        self.responses = list(responses)
        self.prompts_seen: List[str] = []

    def invoke(self, messages: Any) -> AIMessage:
        self.prompts_seen.append("\n".join(getattr(m, "content", str(m)) for m in messages))
        if not self.responses:
            raise RuntimeError("Mock LLM queue exhausted / simulated API failure")
        text = self.responses.pop(0)
        if text == "__RAISE_API_ERROR__":
            raise ConnectionError("Simulated API outage")
        return AIMessage(
            content=text,
            usage_metadata={"input_tokens": 100, "output_tokens": 50, "total_tokens": 150},
        )


def test_prompts_isolate_model_tags_and_human_labels():
    kb = SkillKnowledgeBase(["Python", "Docker", "REST APIs"])
    ret = HybridSkillRetriever(kb, use_embeddings=False)
    res = ret.retrieve("Must know Python and Docker.")
    ext_prompt = build_extractor_prompt(
        jd_id="JD001",
        title="Backend",
        company="Acme",
        description="Must know Python and Docker.",
        retrieval=res,
        policy_summary="Policy",
    )
    assert "Leadership" not in ext_prompt
    assert "model_tags" not in ext_prompt
    assert "human_labels" not in ext_prompt


def test_langgraph_reconciliation_and_invalid_evidence_rejection():
    skills = ["Python", "Docker", "Kubernetes", "Java", "JavaScript"]
    kb = SkillKnowledgeBase(skills)
    ret = HybridSkillRetriever(kb, use_embeddings=False)
    desc = "You must know Python. Docker is a plus, not a must."

    # Call 1 (Extractor): includes Python + hallucinated Kubernetes with fake evidence
    ext_1 = json.dumps(
        {
            "jd_id": "JD001",
            "expected_skills": [
                {"skill": "Python", "importance": "REQUIRED", "evidence": "You must know Python", "reason": "Req", "confidence": 0.95},
                {"skill": "Kubernetes", "importance": "REQUIRED", "evidence": "Uses Kubernetes daily", "reason": "Hallucinated", "confidence": 0.6},
            ],
            "ambiguous_cases": [],
        }
    )
    # Call 2 (Verifier): flags reconciliation due to missing Docker + bad Kubernetes
    ver_1 = json.dumps(
        {
            "jd_id": "JD001",
            "independent_candidates": [
                {"skill": "Python", "importance": "REQUIRED", "evidence": "You must know Python", "reason": "Req", "confidence": 0.95},
                {"skill": "Docker", "importance": "PREFERRED", "evidence": "Docker is a plus, not a must", "reason": "Opt", "confidence": 0.9},
            ],
            "verified_decisions": [
                {"skill": "Python", "verdict": "ACCEPTED", "importance": "REQUIRED", "evidence": "You must know Python", "reason": "Valid"},
                {"skill": "Kubernetes", "verdict": "REJECTED", "importance": "REQUIRED", "evidence": "Uses Kubernetes daily", "reason": "Not in JD"},
                {"skill": "Docker", "verdict": "ADDED", "importance": "PREFERRED", "evidence": "Docker is a plus, not a must", "reason": "Missed bonus"},
            ],
            "ambiguous_cases": [],
            "requires_reconciliation": True,
            "disagreement_notes": ["Added preferred Docker; rejected Kubernetes"],
        }
    )
    # Call 3 (Extractor round 2 after reconciliation): returns malformed JSON first -> triggers repair!
    bad_json = "{not valid json"
    # Call 4 (Repair retry): valid JSON with Python + Docker
    ext_2 = json.dumps(
        {
            "jd_id": "JD001",
            "expected_skills": [
                {"skill": "Python", "importance": "REQUIRED", "evidence": "You must know Python", "reason": "Req", "confidence": 0.95},
                {"skill": "Docker", "importance": "PREFERRED", "evidence": "Docker is a plus, not a must", "reason": "Opt", "confidence": 0.9},
            ],
            "ambiguous_cases": [],
        }
    )
    # Call 5 (Verifier round 2): accepts both, also tests deterministic rejection if invalid evidence slipped through
    ver_2 = json.dumps(
        {
            "jd_id": "JD001",
            "independent_candidates": [],
            "verified_decisions": [
                {"skill": "Python", "verdict": "ACCEPTED", "importance": "REQUIRED", "evidence": "You must know Python", "reason": "OK"},
                {"skill": "Docker", "verdict": "ACCEPTED", "importance": "PREFERRED", "evidence": "Docker is a plus, not a must", "reason": "OK"},
                {"skill": "Java", "verdict": "ACCEPTED", "importance": "REQUIRED", "evidence": "Nonexistent quote", "reason": "Bad evidence"},
            ],
            "ambiguous_cases": [],
            "requires_reconciliation": False,
            "disagreement_notes": [],
        }
    )

    mock_llm = SequencedMockLLM([ext_1, ver_1, bad_json, ext_2, ver_2])
    graph = build_skill_eval_graph(
        llm=mock_llm,
        retriever=ret,
        canonical_skills=skills,
        policy_summary="Policy",
        max_reconciliation_attempts=2,
        max_repair_retries=2,
    )
    out = graph.invoke(
        {
            "jd_id": "JD001",
            "title": "Backend",
            "company": "Lumen Cloud",
            "description": desc,
            "canonical_skills": skills,
            "policy_summary": "Policy",
            "reconciliation_attempt": 0,
            "max_reconciliation_attempts": 2,
            "llm_requests": 0,
            "tokens_used": 0,
            "agent_trace": [],
        }
    )
    final_skills = {s["skill"]: s for s in out["final_expected_skills"]}
    assert set(final_skills.keys()) == {"Python", "Docker"}
    assert final_skills["Python"]["importance"] == "REQUIRED"
    assert final_skills["Docker"]["importance"] == "PREFERRED"
    assert "Java" not in final_skills  # Rejected by deterministic evidence check
    assert out["llm_requests"] == 5
    assert out["tokens_used"] == 750


def test_failed_llm_request_does_not_fabricate_and_allows_retry(tmp_path):
    repo = SkillAuditRepository(db_path=str(tmp_path / "fail.db"))
    skills = ["Python", "SQL"]
    jds = [
        JobDescriptionRecord(
            jd_id="JD001",
            title="Analyst",
            company="Acme",
            description="We need Python and SQL.",
            predicted_keys=["Python"],
        )
    ]
    run_id = repo.create_evaluation_run("hash1", "gemini", "mock", "1.0.0", "1.0.0", "1.0.0", 1)

    failing_llm = SequencedMockLLM(["__RAISE_API_ERROR__"])
    # Create dataset record to satisfy FK
    from schemas.evaluation import DatasetValidationResult
    repo.save_dataset(
        DatasetValidationResult(is_valid=True, jd_count=1, skill_count=2, dataset_hash="hash1"),
        jds,
        skills,
        "1.0.0",
    )

    res = run_evaluation_job(
        repo=repo,
        run_id=run_id,
        jds=jds,
        canonical_skills=skills,
        approach="multi_agent_rag",
        llm_override=failing_llm,
        use_embeddings=False,
    )
    assert res["failed"] == 1
    run_row = repo.get_run(run_id)
    assert run_row["status"] == "PARTIAL"
    assert run_row["failed_jds"] == 1
    assert repo.load_ai_decisions_by_jd(run_id) == {}

    # Retry failed JD with working mock LLM
    working_llm = SequencedMockLLM(
        [
            json.dumps(
                {
                    "jd_id": "JD001",
                    "expected_skills": [
                        {"skill": "Python", "importance": "REQUIRED", "evidence": "We need Python", "reason": "Req", "confidence": 0.9},
                        {"skill": "SQL", "importance": "REQUIRED", "evidence": "and SQL", "reason": "Req", "confidence": 0.9},
                    ],
                    "ambiguous_cases": [],
                }
            ),
            json.dumps(
                {
                    "jd_id": "JD001",
                    "independent_candidates": [],
                    "verified_decisions": [
                        {"skill": "Python", "verdict": "ACCEPTED", "importance": "REQUIRED", "evidence": "We need Python", "reason": "OK"},
                        {"skill": "SQL", "verdict": "ACCEPTED", "importance": "REQUIRED", "evidence": "and SQL", "reason": "OK"},
                    ],
                    "ambiguous_cases": [],
                    "requires_reconciliation": False,
                    "disagreement_notes": [],
                }
            ),
        ]
    )
    res2 = run_evaluation_job(
        repo=repo,
        run_id=run_id,
        jds=jds,
        canonical_skills=skills,
        approach="multi_agent_rag",
        only_jd_ids={"JD001"},
        llm_override=working_llm,
        use_embeddings=False,
    )
    assert res2["processed"] == 1
    assert repo.get_run(run_id)["status"] == "COMPLETED"
    assert "JD001" in repo.load_ai_decisions_by_jd(run_id)
