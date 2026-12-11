"""SQLite repository helpers for datasets, human sessions, AI runs, failures, and improvements."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

from schemas.agent_outputs import FailureRecord, ImprovementProposal
from schemas.evaluation import (
    DatasetValidationResult,
    JobDescriptionRecord,
    SkillCategory,
    SkillDecision,
    SkillImportance,
)
from storage.database import get_connection


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class SkillAuditRepository:
    """Data access layer isolating human evaluation, AI runs, and logs."""

    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path

    # ── Datasets ────────────────────────────────────────────────────────────────
    def save_dataset(
        self,
        validation: DatasetValidationResult,
        jds: List[JobDescriptionRecord],
        canonical_skills: List[str],
        policy_version: str,
    ) -> None:
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO datasets (
                    dataset_hash, jd_count, skill_count, policy_version,
                    canonical_skills_json, jds_json, validation_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    validation.dataset_hash,
                    validation.jd_count,
                    validation.skill_count,
                    policy_version,
                    json.dumps(canonical_skills),
                    json.dumps([j.model_dump() for j in jds]),
                    validation.model_dump_json(),
                    _utc_now(),
                ),
            )

    def load_dataset(
        self, dataset_hash: str
    ) -> Optional[Tuple[DatasetValidationResult, List[JobDescriptionRecord], List[str]]]:
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM datasets WHERE dataset_hash = ?", (dataset_hash,)
            ).fetchone()
        if not row:
            return None
        val = DatasetValidationResult.model_validate_json(row["validation_json"])
        jds = [JobDescriptionRecord.model_validate(item) for item in json.loads(row["jds_json"])]
        skills = json.loads(row["canonical_skills_json"])
        return val, jds, skills

    def list_datasets(self) -> List[Dict]:
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT dataset_hash, jd_count, skill_count, policy_version, created_at FROM datasets ORDER BY created_at DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    # ── Human Evaluation Sessions & Locking ─────────────────────────────────────
    def get_or_create_human_session(
        self, dataset_hash: str, policy_version: str, blind_mode: bool = False
    ) -> Dict:
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                """
                SELECT * FROM human_sessions
                WHERE dataset_hash = ? AND policy_version = ?
                ORDER BY version_number DESC LIMIT 1
                """,
                (dataset_hash, policy_version),
            ).fetchone()
            if row:
                return dict(row)

            session_id = f"hum_{uuid.uuid4().hex[:12]}"
            now = _utc_now()
            conn.execute(
                """
                INSERT INTO human_sessions (
                    session_id, dataset_hash, policy_version, version_number,
                    status, blind_mode, updated_at
                ) VALUES (?, ?, ?, 1, 'IN_PROGRESS', ?, ?)
                """,
                (session_id, dataset_hash, policy_version, int(blind_mode), now),
            )
            row = conn.execute(
                "SELECT * FROM human_sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            return dict(row)

    def get_human_session(self, session_id: str) -> Optional[Dict]:
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM human_sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
        return dict(row) if row else None

    def get_latest_locked_human_session(
        self, dataset_hash: str, policy_version: str
    ) -> Optional[Dict]:
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                """
                SELECT * FROM human_sessions
                WHERE dataset_hash = ? AND policy_version = ? AND status = 'LOCKED'
                ORDER BY version_number DESC LIMIT 1
                """,
                (dataset_hash, policy_version),
            ).fetchone()
        return dict(row) if row else None

    def set_human_blind_mode(self, session_id: str, blind_mode: bool) -> None:
        with get_connection(self.db_path) as conn:
            sess = conn.execute(
                "SELECT status FROM human_sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            if sess and sess["status"] == "LOCKED":
                raise PermissionError("Cannot modify locked human evaluation session.")
            conn.execute(
                "UPDATE human_sessions SET blind_mode = ?, updated_at = ? WHERE session_id = ?",
                (int(blind_mode), _utc_now(), session_id),
            )

    def save_human_jd_decisions(
        self,
        session_id: str,
        jd_id: str,
        decisions: List[Dict],
        bulk_tn_confirmed: bool = False,
        blind_revealed: bool = False,
        is_complete: bool = False,
    ) -> None:
        now = _utc_now()
        with get_connection(self.db_path) as conn:
            sess = conn.execute(
                "SELECT status FROM human_sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            if not sess:
                raise ValueError(f"Human session {session_id} not found.")
            if sess["status"] == "LOCKED":
                raise PermissionError("Human evaluation is locked. Create a new human version to make corrections.")

            conn.execute(
                "DELETE FROM human_decisions WHERE session_id = ? AND jd_id = ?",
                (session_id, jd_id),
            )
            for item in decisions:
                conn.execute(
                    """
                    INSERT INTO human_decisions (
                        session_id, jd_id, skill_key, raw_predicted_tag, is_oov,
                        category, importance, evidence, notes, reviewed, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        session_id,
                        jd_id,
                        item["skill_key"],
                        item.get("raw_predicted_tag", "") or "",
                        int(bool(item.get("is_oov", False))),
                        item["category"],
                        item.get("importance", "NONE"),
                        item.get("evidence", "") or "",
                        item.get("notes", "") or "",
                        int(bool(item.get("reviewed", False))),
                        now,
                    ),
                )
            conn.execute(
                """
                INSERT OR REPLACE INTO human_jd_status (
                    session_id, jd_id, bulk_tn_confirmed, blind_revealed, is_complete, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (session_id, jd_id, int(bulk_tn_confirmed), int(blind_revealed), int(is_complete), now),
            )
            conn.execute(
                "UPDATE human_sessions SET updated_at = ? WHERE session_id = ?",
                (now, session_id),
            )

    def load_human_jd_state(self, session_id: str, jd_id: str) -> Tuple[Dict[str, Dict], Dict]:
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM human_decisions WHERE session_id = ? AND jd_id = ?",
                (session_id, jd_id),
            ).fetchall()
            status_row = conn.execute(
                "SELECT * FROM human_jd_status WHERE session_id = ? AND jd_id = ?",
                (session_id, jd_id),
            ).fetchone()
        decisions_map = {r["skill_key"]: dict(r) for r in rows}
        jd_status = dict(status_row) if status_row else {
            "bulk_tn_confirmed": 0,
            "blind_revealed": 0,
            "is_complete": 0,
        }
        return decisions_map, jd_status

    def load_all_human_decisions(self, session_id: str) -> Dict[str, List[SkillDecision]]:
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM human_decisions WHERE session_id = ? ORDER BY jd_id, skill_key",
                (session_id,),
            ).fetchall()
        grouped: Dict[str, List[SkillDecision]] = {}
        for r in rows:
            if r["category"] == "UNCLASSIFIED":
                continue
            grouped.setdefault(r["jd_id"], []).append(
                SkillDecision(
                    jd_id=r["jd_id"],
                    skill_key=r["skill_key"],
                    raw_predicted_tag=r["raw_predicted_tag"] or None,
                    is_oov=bool(r["is_oov"]),
                    category=SkillCategory(r["category"]),
                    importance=SkillImportance(r["importance"]),
                    evidence=r["evidence"] or "",
                    notes=r["notes"] or "",
                    reviewed=bool(r["reviewed"]),
                )
            )
        return grouped

    def get_human_completion_map(self, session_id: str) -> Dict[str, bool]:
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT jd_id, is_complete FROM human_jd_status WHERE session_id = ?",
                (session_id,),
            ).fetchall()
        return {r["jd_id"]: bool(r["is_complete"]) for r in rows}

    def lock_human_session(self, session_id: str) -> Dict:
        now = _utc_now()
        with get_connection(self.db_path) as conn:
            conn.execute(
                "UPDATE human_sessions SET status = 'LOCKED', locked_at = ?, updated_at = ? WHERE session_id = ?",
                (now, now, session_id),
            )
            row = conn.execute(
                "SELECT * FROM human_sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
        return dict(row)

    def create_new_human_version(self, source_session_id: str, edit_reason: str) -> Dict:
        if not edit_reason.strip():
            raise ValueError("A recorded reason is required to create a new human label version.")
        now = _utc_now()
        with get_connection(self.db_path) as conn:
            src = conn.execute(
                "SELECT * FROM human_sessions WHERE session_id = ?", (source_session_id,)
            ).fetchone()
            if not src:
                raise ValueError("Source human session not found.")

            new_id = f"hum_{uuid.uuid4().hex[:12]}"
            new_ver = int(src["version_number"]) + 1
            conn.execute(
                """
                INSERT INTO human_sessions (
                    session_id, dataset_hash, policy_version, version_number,
                    status, blind_mode, edit_reason, updated_at
                ) VALUES (?, ?, ?, ?, 'IN_PROGRESS', ?, ?, ?)
                """,
                (
                    new_id,
                    src["dataset_hash"],
                    src["policy_version"],
                    new_ver,
                    src["blind_mode"],
                    edit_reason.strip(),
                    now,
                ),
            )
            # Copy existing decisions into the new version for editing
            conn.execute(
                """
                INSERT INTO human_decisions (
                    session_id, jd_id, skill_key, raw_predicted_tag, is_oov,
                    category, importance, evidence, notes, reviewed, updated_at
                )
                SELECT ?, jd_id, skill_key, raw_predicted_tag, is_oov,
                       category, importance, evidence, notes, reviewed, ?
                FROM human_decisions WHERE session_id = ?
                """,
                (new_id, now, source_session_id),
            )
            conn.execute(
                """
                INSERT INTO human_jd_status (
                    session_id, jd_id, bulk_tn_confirmed, blind_revealed, is_complete, updated_at
                )
                SELECT ?, jd_id, bulk_tn_confirmed, blind_revealed, is_complete, ?
                FROM human_jd_status WHERE session_id = ?
                """,
                (new_id, now, source_session_id),
            )
            row = conn.execute(
                "SELECT * FROM human_sessions WHERE session_id = ?", (new_id,)
            ).fetchone()
        return dict(row)

    # ── AI Evaluation Runs ──────────────────────────────────────────────────────
    def create_evaluation_run(
        self,
        dataset_hash: str,
        provider: str,
        model_name: str,
        prompt_version: str,
        rag_version: str,
        policy_version: str,
        total_jds: int,
        approach: str = "multi_agent_rag",
        changes_made: str = "",
        human_version: Optional[int] = None,
    ) -> str:
        run_id = f"run_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        now = _utc_now()
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO evaluation_runs (
                    run_id, dataset_hash, approach, provider, model_name,
                    prompt_version, rag_version, policy_version, human_version,
                    status, total_jds, changes_made, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'RUNNING', ?, ?, ?, ?)
                """,
                (
                    run_id,
                    dataset_hash,
                    approach,
                    provider,
                    model_name,
                    prompt_version,
                    rag_version,
                    policy_version,
                    human_version,
                    total_jds,
                    changes_made,
                    now,
                    now,
                ),
            )
        return run_id

    def update_run_progress(
        self,
        run_id: str,
        status: Optional[str] = None,
        current_jd_id: Optional[str] = None,
        current_agent: Optional[str] = None,
        completed_jds: Optional[int] = None,
        failed_jds: Optional[int] = None,
        processing_time_sec: Optional[float] = None,
        total_llm_requests: Optional[int] = None,
        total_tokens: Optional[int] = None,
        metrics_dict: Optional[Dict] = None,
        error_distribution: Optional[Dict] = None,
        human_version: Optional[int] = None,
    ) -> None:
        fields: List[str] = ["updated_at = ?"]
        values: List[object] = [_utc_now()]
        mapping = {
            "status": status,
            "current_jd_id": current_jd_id,
            "current_agent": current_agent,
            "completed_jds": completed_jds,
            "failed_jds": failed_jds,
            "processing_time_sec": processing_time_sec,
            "total_llm_requests": total_llm_requests,
            "total_tokens": total_tokens,
            "human_version": human_version,
        }
        for col, val in mapping.items():
            if val is not None:
                fields.append(f"{col} = ?")
                values.append(val)
        if metrics_dict is not None:
            fields.append("metrics_json = ?")
            values.append(json.dumps(metrics_dict))
        if error_distribution is not None:
            fields.append("error_distribution_json = ?")
            values.append(json.dumps(error_distribution))

        values.append(run_id)
        sql = f"UPDATE evaluation_runs SET {', '.join(fields)} WHERE run_id = ?"
        with get_connection(self.db_path) as conn:
            conn.execute(sql, tuple(values))

    def save_ai_jd_result(
        self,
        run_id: str,
        jd_id: str,
        status: str,
        expected_skills: List[Dict],
        ambiguous_cases: List[Dict],
        decisions: List[SkillDecision],
        agent_trace: Dict,
        error_message: str = "",
        llm_requests: int = 0,
        tokens_used: int = 0,
        latency_sec: float = 0.0,
    ) -> None:
        now = _utc_now()
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO ai_jd_results (
                    run_id, jd_id, status, expected_skills_json, ambiguous_cases_json,
                    decisions_json, agent_trace_json, error_message,
                    llm_requests, tokens_used, latency_sec, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    jd_id,
                    status,
                    json.dumps(expected_skills),
                    json.dumps(ambiguous_cases),
                    json.dumps([d.model_dump() for d in decisions]),
                    json.dumps(agent_trace),
                    error_message,
                    llm_requests,
                    tokens_used,
                    latency_sec,
                    now,
                ),
            )
            # Recompute run counts atomically
            rows = conn.execute(
                "SELECT status, llm_requests, tokens_used, latency_sec FROM ai_jd_results WHERE run_id = ?",
                (run_id,),
            ).fetchall()
            completed = sum(1 for r in rows if r["status"] == "COMPLETED")
            failed = sum(1 for r in rows if r["status"] == "FAILED")
            reqs = sum(int(r["llm_requests"] or 0) for r in rows)
            toks = sum(int(r["tokens_used"] or 0) for r in rows)
            lat = sum(float(r["latency_sec"] or 0.0) for r in rows)
            conn.execute(
                """
                UPDATE evaluation_runs
                SET completed_jds = ?, failed_jds = ?, total_llm_requests = ?,
                    total_tokens = ?, processing_time_sec = ?, updated_at = ?
                WHERE run_id = ?
                """,
                (completed, failed, reqs, toks, lat, now, run_id),
            )

    def get_run(self, run_id: str) -> Optional[Dict]:
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM evaluation_runs WHERE run_id = ?", (run_id,)
            ).fetchone()
        return dict(row) if row else None

    def list_runs(self, dataset_hash: Optional[str] = None) -> List[Dict]:
        with get_connection(self.db_path) as conn:
            if dataset_hash:
                rows = conn.execute(
                    "SELECT * FROM evaluation_runs WHERE dataset_hash = ? ORDER BY created_at DESC",
                    (dataset_hash,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM evaluation_runs ORDER BY created_at DESC"
                ).fetchall()
        return [dict(r) for r in rows]

    def load_ai_jd_results(self, run_id: str) -> List[Dict]:
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM ai_jd_results WHERE run_id = ? ORDER BY jd_id",
                (run_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def load_ai_decisions_by_jd(self, run_id: str) -> Dict[str, List[SkillDecision]]:
        rows = self.load_ai_jd_results(run_id)
        out: Dict[str, List[SkillDecision]] = {}
        for r in rows:
            if r["status"] != "COMPLETED":
                continue
            out[r["jd_id"]] = [
                SkillDecision.model_validate(item)
                for item in json.loads(r["decisions_json"])
            ]
        return out

    # ── Failure Records, Proposals & Logs ───────────────────────────────────────
    def save_failure_records(
        self, run_id: str, dataset_hash: str, human_session_id: str, records: List[FailureRecord]
    ) -> None:
        now = _utc_now()
        with get_connection(self.db_path) as conn:
            conn.execute("DELETE FROM failure_records WHERE run_id = ?", (run_id,))
            for rec in records:
                conn.execute(
                    """
                    INSERT INTO failure_records (
                        run_id, dataset_hash, human_session_id, jd_id, skill, track,
                        human_category, model_or_ai_category, error_category, secondary_category,
                        evidence, suspected_root_cause, cause_status, recommended_fix,
                        validation_method, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run_id,
                        dataset_hash,
                        human_session_id,
                        rec.jd_id,
                        rec.skill,
                        rec.track,
                        rec.human_category,
                        rec.model_or_ai_category,
                        rec.error_category.value,
                        rec.secondary_category.value if rec.secondary_category else "",
                        rec.evidence,
                        rec.suspected_root_cause,
                        rec.cause_status,
                        rec.recommended_fix,
                        rec.validation_method,
                        now,
                    ),
                )

    def load_failure_records(self, run_id: str) -> List[Dict]:
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM failure_records WHERE run_id = ? ORDER BY id", (run_id,)
            ).fetchall()
        return [dict(r) for r in rows]

    def save_improvement_proposals(
        self, run_id: str, dataset_hash: str, proposals: List[ImprovementProposal]
    ) -> None:
        now = _utc_now()
        with get_connection(self.db_path) as conn:
            for prop in proposals:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO improvement_proposals (
                        proposal_id, run_id, dataset_hash, title, target_component,
                        priority, rationale, proposed_change, regression_tests_json,
                        success_criteria, status, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        prop.proposal_id,
                        run_id,
                        dataset_hash,
                        prop.title,
                        prop.target_component,
                        prop.priority,
                        prop.rationale,
                        prop.proposed_change,
                        json.dumps(prop.regression_tests),
                        prop.success_criteria,
                        prop.status,
                        now,
                        now,
                    ),
                )

    def load_improvement_proposals(self, run_id: str) -> List[Dict]:
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM improvement_proposals WHERE run_id = ? ORDER BY created_at",
                (run_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def update_proposal_status(self, proposal_id: str, status: str) -> None:
        with get_connection(self.db_path) as conn:
            conn.execute(
                "UPDATE improvement_proposals SET status = ?, updated_at = ? WHERE proposal_id = ?",
                (status, _utc_now(), proposal_id),
            )

    def append_log(
        self,
        run_id: str,
        message: str,
        jd_id: str = "",
        agent_name: str = "",
        level: str = "INFO",
        details: Optional[Dict] = None,
    ) -> None:
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO run_logs (run_id, jd_id, agent_name, level, message, details_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (run_id, jd_id, agent_name, level, message, json.dumps(details or {}), _utc_now()),
            )

    def load_run_logs(self, run_id: str) -> List[Dict]:
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM run_logs WHERE run_id = ? ORDER BY id", (run_id,)
            ).fetchall()
        return [dict(r) for r in rows]
