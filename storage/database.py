"""SQLite database initialization and connection management."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

from config.settings import get_settings


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS datasets (
    dataset_hash TEXT PRIMARY KEY,
    jd_count INTEGER NOT NULL,
    skill_count INTEGER NOT NULL,
    policy_version TEXT NOT NULL,
    canonical_skills_json TEXT NOT NULL,
    jds_json TEXT NOT NULL,
    validation_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS human_sessions (
    session_id TEXT PRIMARY KEY,
    dataset_hash TEXT NOT NULL,
    policy_version TEXT NOT NULL,
    version_number INTEGER NOT NULL DEFAULT 1,
    status TEXT NOT NULL DEFAULT 'IN_PROGRESS', -- IN_PROGRESS | LOCKED | SUPERSEDED
    blind_mode INTEGER NOT NULL DEFAULT 0,
    edit_reason TEXT DEFAULT '',
    locked_at TEXT DEFAULT '',
    updated_at TEXT NOT NULL,
    FOREIGN KEY (dataset_hash) REFERENCES datasets(dataset_hash)
);

CREATE TABLE IF NOT EXISTS human_decisions (
    session_id TEXT NOT NULL,
    jd_id TEXT NOT NULL,
    skill_key TEXT NOT NULL,
    raw_predicted_tag TEXT DEFAULT '',
    is_oov INTEGER NOT NULL DEFAULT 0,
    category TEXT NOT NULL, -- UNCLASSIFIED | TP | FP | FN | TN
    importance TEXT NOT NULL DEFAULT 'NONE', -- REQUIRED | PREFERRED | NONE
    evidence TEXT DEFAULT '',
    notes TEXT DEFAULT '',
    reviewed INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (session_id, jd_id, skill_key),
    FOREIGN KEY (session_id) REFERENCES human_sessions(session_id)
);

CREATE TABLE IF NOT EXISTS human_jd_status (
    session_id TEXT NOT NULL,
    jd_id TEXT NOT NULL,
    bulk_tn_confirmed INTEGER NOT NULL DEFAULT 0,
    blind_revealed INTEGER NOT NULL DEFAULT 0,
    is_complete INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (session_id, jd_id),
    FOREIGN KEY (session_id) REFERENCES human_sessions(session_id)
);

CREATE TABLE IF NOT EXISTS evaluation_runs (
    run_id TEXT PRIMARY KEY,
    dataset_hash TEXT NOT NULL,
    approach TEXT NOT NULL DEFAULT 'multi_agent_rag',
    provider TEXT NOT NULL,
    model_name TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    rag_version TEXT NOT NULL,
    policy_version TEXT NOT NULL,
    human_version INTEGER DEFAULT NULL,
    status TEXT NOT NULL DEFAULT 'RUNNING', -- RUNNING | PAUSED | COMPLETED | FAILED
    total_jds INTEGER NOT NULL DEFAULT 0,
    completed_jds INTEGER NOT NULL DEFAULT 0,
    failed_jds INTEGER NOT NULL DEFAULT 0,
    current_jd_id TEXT DEFAULT '',
    current_agent TEXT DEFAULT '',
    processing_time_sec REAL DEFAULT 0.0,
    total_llm_requests INTEGER DEFAULT 0,
    total_tokens INTEGER DEFAULT 0,
    metrics_json TEXT DEFAULT '{}',
    error_distribution_json TEXT DEFAULT '{}',
    changes_made TEXT DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (dataset_hash) REFERENCES datasets(dataset_hash)
);

CREATE TABLE IF NOT EXISTS ai_jd_results (
    run_id TEXT NOT NULL,
    jd_id TEXT NOT NULL,
    status TEXT NOT NULL, -- COMPLETED | FAILED
    expected_skills_json TEXT NOT NULL DEFAULT '[]',
    ambiguous_cases_json TEXT NOT NULL DEFAULT '[]',
    decisions_json TEXT NOT NULL DEFAULT '[]',
    agent_trace_json TEXT NOT NULL DEFAULT '{}',
    error_message TEXT DEFAULT '',
    llm_requests INTEGER DEFAULT 0,
    tokens_used INTEGER DEFAULT 0,
    latency_sec REAL DEFAULT 0.0,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (run_id, jd_id),
    FOREIGN KEY (run_id) REFERENCES evaluation_runs(run_id)
);

CREATE TABLE IF NOT EXISTS failure_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    dataset_hash TEXT NOT NULL,
    human_session_id TEXT NOT NULL,
    jd_id TEXT NOT NULL,
    skill TEXT NOT NULL,
    track TEXT NOT NULL,
    human_category TEXT NOT NULL,
    model_or_ai_category TEXT NOT NULL,
    error_category TEXT NOT NULL,
    secondary_category TEXT DEFAULT '',
    evidence TEXT DEFAULT '',
    suspected_root_cause TEXT NOT NULL,
    cause_status TEXT NOT NULL,
    recommended_fix TEXT NOT NULL,
    validation_method TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS improvement_proposals (
    proposal_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    dataset_hash TEXT NOT NULL,
    title TEXT NOT NULL,
    target_component TEXT NOT NULL,
    priority TEXT NOT NULL,
    rationale TEXT NOT NULL,
    proposed_change TEXT NOT NULL,
    regression_tests_json TEXT NOT NULL,
    success_criteria TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'PENDING_APPROVAL',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS run_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    jd_id TEXT DEFAULT '',
    agent_name TEXT DEFAULT '',
    level TEXT NOT NULL DEFAULT 'INFO',
    message TEXT NOT NULL,
    details_json TEXT DEFAULT '{}',
    created_at TEXT NOT NULL
);
"""


def get_db_path(db_path: Optional[str] = None) -> Path:
    path = Path(db_path or get_settings().sqlite_db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def init_db(db_path: Optional[str] = None) -> Path:
    target = get_db_path(db_path)
    with sqlite3.connect(target, timeout=30.0) as conn:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.executescript(SCHEMA_SQL)
        conn.commit()
    return target


@contextmanager
def get_connection(db_path: Optional[str] = None) -> Iterator[sqlite3.Connection]:
    target = init_db(db_path)
    conn = sqlite3.connect(target, timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
