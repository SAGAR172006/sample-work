"""Page 1 — Setup, Dataset Validation, LLM Configuration, and Safe AI Execution."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd
import streamlit as st

from config.settings import get_settings
from rag.normalization import validate_and_load_datasets
from schemas.evaluation import DatasetValidationResult, JobDescriptionRecord
from storage.repositories import SkillAuditRepository

BASE_DIR = Path(__file__).resolve().parent.parent


def _spawn_worker(
    run_id: str,
    dataset_hash: str,
    db_path: str,
    api_key: str,
    base_url: str,
    only_failed: bool = False,
) -> int:
    env = os.environ.copy()
    if api_key:
        env["SKILLAUDIT_RUNTIME_API_KEY"] = api_key
    if base_url:
        env["SKILLAUDIT_RUNTIME_BASE_URL"] = base_url
    env["PYTHONUNBUFFERED"] = "1"

    cmd = [
        sys.executable,
        "-m",
        "workflow.worker",
        "--run-id",
        run_id,
        "--dataset-hash",
        dataset_hash,
        "--db-path",
        db_path,
    ]
    if only_failed:
        cmd.append("--only-failed")

    log_dir = BASE_DIR / "outputs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = open(log_dir / f"worker_{run_id}.log", "a", encoding="utf-8")
    kwargs: Dict = {}
    if sys.platform == "win32" and hasattr(subprocess, "CREATE_NO_WINDOW"):
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

    proc = subprocess.Popen(
        cmd,
        cwd=str(BASE_DIR),
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        **kwargs,
    )
    return proc.pid


def render_setup_page(repo: SkillAuditRepository) -> None:
    settings = get_settings()
    st.header("1. Setup & AI Evaluation")
    st.caption(
        "Upload the job descriptions CSV and approved canonical skill list CSV. "
        "AI classification labels remain hidden until Human Evaluation is submitted and locked."
    )

    # ── Dataset Upload / Quick Load ────────────────────────────────────────────
    col_u1, col_u2 = st.columns(2)
    with col_u1:
        jd_file = st.file_uploader(
            "Upload job-descriptions-tagged.csv",
            type=["csv"],
            key="upload_jd_csv",
        )
    with col_u2:
        skill_file = st.file_uploader(
            "Upload skill-list.csv",
            type=["csv"],
            key="upload_skill_csv",
        )

    sample_jd_path = BASE_DIR / "data" / "job-descriptions-tagged.csv"
    sample_skill_path = BASE_DIR / "data" / "skill-list.csv"

    c_btn1, c_btn2 = st.columns([1, 2])
    with c_btn1:
        load_sample = st.button(
            "Load Bundled Datasets (data/)",
            disabled=not (sample_jd_path.exists() and sample_skill_path.exists()),
            use_container_width=True,
        )

    jd_bytes = jd_file.getvalue() if jd_file is not None else None
    skill_bytes = skill_file.getvalue() if skill_file is not None else None

    if load_sample and sample_jd_path.exists() and sample_skill_path.exists():
        jd_bytes = sample_jd_path.read_bytes()
        skill_bytes = sample_skill_path.read_bytes()

    if jd_bytes is not None and skill_bytes is not None:
        validation, jds, canonical_skills = validate_and_load_datasets(
            jd_bytes=jd_bytes,
            skill_bytes=skill_bytes,
            policy_version=settings.policy_version,
        )
        if validation.is_valid:
            repo.save_dataset(validation, jds, canonical_skills, settings.policy_version)
            st.session_state["active_dataset_hash"] = validation.dataset_hash
            st.session_state["validation_result"] = validation.model_dump()
        else:
            st.error("Dataset validation failed:")
            for err in validation.errors:
                st.error(f"• {err}")

    # Load active dataset from SQLite if present
    active_hash = st.session_state.get("active_dataset_hash")
    if not active_hash:
        saved = repo.list_datasets()
        if saved:
            active_hash = saved[0]["dataset_hash"]
            st.session_state["active_dataset_hash"] = active_hash

    if not active_hash:
        st.info("Upload both CSV files or click 'Load Bundled Datasets (data/)' to begin.")
        return

    loaded = repo.load_dataset(active_hash)
    if not loaded:
        st.warning("Active dataset could not be loaded from persistence.")
        return
    validation, jds, canonical_skills = loaded

    # ── Validation Summary ─────────────────────────────────────────────────────
    st.subheader("Dataset Validation Summary")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Job Descriptions", validation.jd_count)
    m2.metric("Canonical Skills", validation.skill_count)
    m3.metric("Synonym Normalizations", validation.synonym_normalized_count)
    m4.metric("OOV Tag Occurrences", validation.oov_tag_count)
    m5.metric("Ambiguous Tags", validation.ambiguous_tag_count)

    st.caption(
        f"Dataset Hash: `{validation.dataset_hash}` | Policy v{settings.policy_version} | "
        f"Encodings: JD={validation.jd_encoding}, Skills={validation.skill_encoding}"
    )
    if validation.warnings:
        with st.expander(f"Validation Warnings ({len(validation.warnings)})", expanded=False):
            for w in validation.warnings:
                st.warning(w)

    st.divider()

    # ── LLM Provider & Run Controls ────────────────────────────────────────────
    st.subheader("AI Evaluation Configuration & Execution")
    col_p1, col_p2, col_p3 = st.columns(3)
    with col_p1:
        provider = st.selectbox(
            "LLM Provider",
            options=["gemini", "ollama"],
            index=0 if settings.llm_provider == "gemini" else 1,
        )
    with col_p2:
        default_model = settings.gemini_model if provider == "gemini" else settings.ollama_model
        model_name = st.text_input("Model Name", value=default_model)
    with col_p3:
        approach = st.selectbox(
            "Evaluation Approach",
            options=["multi_agent_rag", "rule_based", "single_llm", "single_llm_rag"],
            format_func=lambda x: {
                "multi_agent_rag": "Multi-Agent LLM + RAG + Verification (Primary)",
                "rule_based": "Rule-Based Baseline (No LLM)",
                "single_llm": "Single LLM Extraction",
                "single_llm_rag": "Single LLM + RAG",
            }[x],
        )

    api_key = ""
    base_url = settings.ollama_base_url
    if provider == "gemini" and approach != "rule_based":
        api_key = st.text_input(
            "Gemini API Key (kept in memory only, never saved to DB)",
            value=settings.gemini_api_key,
            type="password",
        )
    elif provider == "ollama" and approach != "rule_based":
        base_url = st.text_input("Ollama Base URL", value=settings.ollama_base_url)

    human_sess = repo.get_or_create_human_session(active_hash, settings.policy_version)
    human_locked = human_sess["status"] == "LOCKED"
    human_ver = int(human_sess["version_number"]) if human_locked else None

    b1, b2, b3, b4 = st.columns(4)
    start_worker_btn = b1.button(
        "Start AI Run (Detached Worker)",
        type="primary",
        use_container_width=True,
    )
    sync_run_btn = b2.button("Run Synchronously", use_container_width=True)
    refresh_btn = b3.button("Refresh Run Status", use_container_width=True)

    if start_worker_btn or sync_run_btn:
        if approach != "rule_based" and provider == "gemini" and not api_key.strip():
            st.error("Please enter a valid Gemini API key or switch to Ollama / Rule-Based Baseline.")
        else:
            run_id = repo.create_evaluation_run(
                dataset_hash=active_hash,
                provider="deterministic" if approach == "rule_based" else provider,
                model_name="lexical_rules" if approach == "rule_based" else model_name,
                prompt_version=settings.prompt_version,
                rag_version=settings.kb_version,
                policy_version=settings.policy_version,
                total_jds=len(jds),
                approach=approach,
                human_version=human_ver,
            )
            st.session_state["active_run_id"] = run_id

            if start_worker_btn:
                pid = _spawn_worker(
                    run_id=run_id,
                    dataset_hash=active_hash,
                    db_path=str(repo.db_path or settings.sqlite_db_path),
                    api_key=api_key.strip(),
                    base_url=base_url.strip(),
                )
                st.success(
                    f"Started detached worker (PID {pid}) for run `{run_id}`. "
                    "You can switch to Page 2 (Human Evaluation) immediately without waiting."
                )
            else:
                from workflow.worker import run_evaluation_job

                prog = st.progress(0.0, text="Running AI evaluation...")
                status_box = st.empty()

                def _cb(jd_id: str, agent_name: str, done_cnt: int, fail_cnt: int) -> None:
                    frac = min(1.0, (done_cnt + fail_cnt) / max(1, len(jds)))
                    prog.progress(frac, text=f"{jd_id} — {agent_name} ({done_cnt}/{len(jds)} completed)")
                    status_box.info(f"Current JD: `{jd_id}` | Current Agent: **{agent_name}**")

                try:
                    run_evaluation_job(
                        repo=repo,
                        run_id=run_id,
                        jds=jds,
                        canonical_skills=canonical_skills,
                        approach=approach,
                        provider=provider,
                        model_name=model_name,
                        api_key=api_key.strip(),
                        base_url=base_url.strip(),
                        on_progress=_cb,
                    )
                    prog.progress(1.0, text="Run finished.")
                    st.rerun()
                except Exception as exc:
                    repo.update_run_progress(run_id, status="FAILED", current_agent=f"Error: {exc}")
                    st.error(f"Run failed: {exc}")

    # ── Existing Runs & Operational Status (NO AI labels revealed!) ────────────
    runs = repo.list_runs(active_hash)
    if runs:
        st.subheader("AI Run Monitor (Operational Status Only)")
        run_options = {
            f"{r['run_id']} | {r['approach']} | {r['status']} ({r['completed_jds']}/{r['total_jds']})": r["run_id"]
            for r in runs
        }
        selected_label = st.selectbox("Select Evaluation Run", options=list(run_options.keys()))
        sel_run_id = run_options[selected_label]
        st.session_state["active_run_id"] = sel_run_id
        run = repo.get_run(sel_run_id)
        if run:
            total = max(1, int(run["total_jds"]))
            done = int(run["completed_jds"])
            failed = int(run["failed_jds"])
            pct = min(1.0, (done + failed) / total)
            st.progress(pct, text=f"{pct * 100:.1f}% processed ({done} completed, {failed} failed)")

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Status", run["status"])
            c2.metric("Current JD", run["current_jd_id"] or "—")
            c3.metric("Current Agent", run["current_agent"] or "—")
            c4.metric("Completed / Failed", f"{done} / {failed}")

            ctrl1, ctrl2, ctrl3 = st.columns(3)
            if ctrl1.button("Stop Processing Safely", disabled=run["status"] != "RUNNING"):
                repo.update_run_progress(sel_run_id, status="PAUSED", current_agent="Stopping safely...")
                st.warning("Pause signal saved. Worker will halt cleanly after the current JD.")
                st.rerun()

            if ctrl2.button(
                "Resume Incomplete Run",
                disabled=run["status"] not in ("PAUSED", "PARTIAL", "FAILED"),
            ):
                if run["approach"] != "rule_based" and run["provider"] == "gemini" and not api_key.strip():
                    st.error("Enter Gemini API key above to resume.")
                else:
                    pid = _spawn_worker(
                        run_id=sel_run_id,
                        dataset_hash=active_hash,
                        db_path=str(repo.db_path or settings.sqlite_db_path),
                        api_key=api_key.strip(),
                        base_url=base_url.strip(),
                        only_failed=False,
                    )
                    st.success(f"Resumed run `{sel_run_id}` in worker PID {pid}.")

            if ctrl3.button("Retry Failed JDs", disabled=failed == 0):
                if run["approach"] != "rule_based" and run["provider"] == "gemini" and not api_key.strip():
                    st.error("Enter Gemini API key above to retry failed JDs.")
                else:
                    pid = _spawn_worker(
                        run_id=sel_run_id,
                        dataset_hash=active_hash,
                        db_path=str(repo.db_path or settings.sqlite_db_path),
                        api_key=api_key.strip(),
                        base_url=base_url.strip(),
                        only_failed=True,
                    )
                    st.success(f"Retrying {failed} failed JDs in worker PID {pid}.")

            jd_rows = repo.load_ai_jd_results(sel_run_id)
            failed_rows = [r for r in jd_rows if r["status"] == "FAILED"]
            if failed_rows:
                with st.expander(f"Failed JDs ({len(failed_rows)})", expanded=True):
                    st.dataframe(
                        pd.DataFrame(
                            [{"jd_id": r["jd_id"], "error": r["error_message"]} for r in failed_rows]
                        ),
                        use_container_width=True,
                        hide_index=True,
                    )

            if not human_locked:
                st.info(
                    "Isolation Active: AI-extracted skills and classifications are hidden until "
                    "Human Evaluation is submitted and locked on Page 2."
                )

    if refresh_btn:
        st.rerun()
