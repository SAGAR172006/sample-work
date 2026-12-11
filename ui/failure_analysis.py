"""Page 4 — Failure Analysis, Improvement Plan, Version History, and Anonymous Export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import pandas as pd
import streamlit as st

from agents.failure_analyst import analyze_failures
from agents.improvement_agent import generate_improvement_plan
from agents.llm_factory import create_chat_model
from config.settings import get_settings
from evaluation.comparison import compare_human_and_ai_categories
from reports.export import export_submission_package
from schemas.agent_outputs import ErrorCategory, FailureRecord, ImprovementProposal
from storage.repositories import SkillAuditRepository

BASE_DIR = Path(__file__).resolve().parent.parent


def render_failure_analysis_page(repo: SkillAuditRepository) -> None:
    settings = get_settings()
    st.header("4. Failure Analysis, Improvements & Export")

    active_hash = st.session_state.get("active_dataset_hash")
    if not active_hash:
        st.warning("Load datasets on Page 1 first.")
        return

    loaded = repo.load_dataset(active_hash)
    if not loaded:
        st.error("Dataset not found.")
        return
    _, jds, canonical_skills = loaded

    locked_human = repo.get_latest_locked_human_session(active_hash, settings.policy_version)
    human_sess = locked_human or repo.get_or_create_human_session(active_hash, settings.policy_version)
    human_by_jd = repo.load_all_human_decisions(human_sess["session_id"])

    if not human_by_jd:
        st.info("Complete and save at least some Human Evaluation on Page 2 before running Failure Analysis or Exporting.")
        return

    runs = [r for r in repo.list_runs(active_hash) if r["status"] == "COMPLETED"]
    selected_run = None
    ai_by_jd = {}
    ai_traces_by_jd: Dict[str, Dict] = {}
    comparison_rows: List[Dict] = []

    if runs:
        run_opts = {f"{r['run_id']} | {r['approach']} | {r['model_name']}": r for r in runs}
        sel_label = st.selectbox("Selected Completed AI Run", options=list(run_opts.keys()))
        selected_run = run_opts[sel_label]
        ai_by_jd = repo.load_ai_decisions_by_jd(selected_run["run_id"])
        for row in repo.load_ai_jd_results(selected_run["run_id"]):
            ai_traces_by_jd[row["jd_id"]] = json.loads(row["agent_trace_json"] or "{}")
        if locked_human and ai_by_jd:
            _, comparison_rows = compare_human_and_ai_categories(human_by_jd, ai_by_jd)

    # ── Failure Analysis & Improvement Generation ─────────────────────────────
    use_llm_enrich = st.checkbox(
        "Use LLM enrichment for pattern synthesis & improvement plan (optional)",
        value=False,
    )
    enrich_key = ""
    if use_llm_enrich and settings.llm_provider == "gemini":
        enrich_key = st.text_input("Gemini API Key (optional for enrichment)", value=settings.gemini_api_key, type="password")

    run_id_key = selected_run["run_id"] if selected_run else "human_only_baseline"

    if st.button("Run Failure Analysis & Generate Improvement Plan", type="primary"):
        llm = None
        if use_llm_enrich:
            try:
                llm = create_chat_model(api_key=enrich_key)
            except Exception as exc:
                st.warning(f"LLM unavailable ({exc}); running deterministic analysis.")

        report, _, _ = analyze_failures(
            jds=jds,
            human_by_jd=human_by_jd,
            comparison_rows=comparison_rows,
            ai_traces_by_jd=ai_traces_by_jd,
            llm=llm,
        )
        repo.save_failure_records(
            run_id=run_id_key,
            dataset_hash=active_hash,
            human_session_id=human_sess["session_id"],
            records=report.failure_records,
        )
        if selected_run:
            err_dist: Dict[str, int] = {}
            for rec in report.failure_records:
                k = f"{rec.track}:{rec.error_category.value}"
                err_dist[k] = err_dist.get(k, 0) + 1
            repo.update_run_progress(run_id_key, error_distribution=err_dist)

        plan, _, _ = generate_improvement_plan(
            records=report.failure_records,
            metrics_summary=json.loads(selected_run["metrics_json"]) if selected_run else {},
            llm=llm,
        )
        repo.save_improvement_proposals(run_id=run_id_key, dataset_hash=active_hash, proposals=plan.proposals)
        st.session_state["last_failure_patterns"] = {
            "orig": report.original_model_patterns,
            "ai": report.ai_agent_patterns,
        }
        st.success(f"Categorized {len(report.failure_records)} errors and generated {len(plan.proposals)} proposals.")
        st.rerun()

    # Display persisted failure records
    saved_failures_raw = repo.load_failure_records(run_id_key)
    saved_failures = [
        FailureRecord(
            jd_id=r["jd_id"],
            skill=r["skill"],
            track=r["track"],
            human_category=r["human_category"],
            model_or_ai_category=r["model_or_ai_category"],
            error_category=ErrorCategory(r["error_category"]),
            secondary_category=ErrorCategory(r["secondary_category"]) if r["secondary_category"] else None,
            evidence=r["evidence"],
            suspected_root_cause=r["suspected_root_cause"],
            cause_status=r["cause_status"],
            recommended_fix=r["recommended_fix"],
            validation_method=r["validation_method"],
        )
        for r in saved_failures_raw
    ]

    if saved_failures:
        st.subheader("Categorized Error Analysis")
        fail_df = pd.DataFrame([f.model_dump() for f in saved_failures])
        t1, t2 = st.tabs(["Original Model Errors", "Multi-Agent AI Disagreements"])
        with t1:
            orig_df = fail_df[fail_df["track"] == "ORIGINAL_MODEL"]
            st.caption(f"Total Original Model Errors: {len(orig_df)}")
            if not orig_df.empty:
                st.bar_chart(orig_df["error_category"].value_counts())
                st.dataframe(orig_df, use_container_width=True, hide_index=True)
        with t2:
            ai_df = fail_df[fail_df["track"] == "MULTI_AGENT_AI"]
            st.caption(f"Total Multi-Agent AI Disagreements: {len(ai_df)}")
            if not ai_df.empty:
                st.bar_chart(ai_df["error_category"].value_counts())
                st.dataframe(ai_df, use_container_width=True, hide_index=True)

    # Display Improvement Proposals with Human Approval
    saved_props_raw = repo.load_improvement_proposals(run_id_key)
    saved_proposals = [
        ImprovementProposal(
            proposal_id=p["proposal_id"],
            title=p["title"],
            target_component=p["target_component"],
            priority=p["priority"],
            rationale=p["rationale"],
            proposed_change=p["proposed_change"],
            regression_tests=json.loads(p["regression_tests_json"]),
            success_criteria=p["success_criteria"],
            status=p["status"],
        )
        for p in saved_props_raw
    ]

    if saved_proposals:
        st.subheader("Improvement Proposals (Human Approval Required)")
        for prop in saved_proposals:
            with st.expander(f"[{prop.status}] {prop.priority} — {prop.title} ({prop.target_component})", expanded=True):
                st.write(f"**Rationale:** {prop.rationale}")
                st.write(f"**Proposed Change:** {prop.proposed_change}")
                st.write(f"**Success Criteria:** {prop.success_criteria}")
                st.write(f"**Regression Tests:** {', '.join(prop.regression_tests)}")
                b1, b2 = st.columns(2)
                if b1.button("Approve Proposal", key=f"app_{prop.proposal_id}"):
                    repo.update_proposal_status(prop.proposal_id, "APPROVED")
                    st.rerun()
                if b2.button("Reject Proposal", key=f"rej_{prop.proposal_id}"):
                    repo.update_proposal_status(prop.proposal_id, "REJECTED")
                    st.rerun()

    # ── Versioned Run Comparison Table ────────────────────────────────────────
    st.divider()
    st.subheader("Versioned Evaluation Run History")
    all_runs = repo.list_runs(active_hash)
    if all_runs:
        hist_rows = []
        for idx, r in enumerate(reversed(all_runs), start=1):
            m = json.loads(r["metrics_json"] or "{}")
            ag = m.get("agent_vs_human") or {}
            agr = m.get("agreement") or {}
            hist_rows.append(
                {
                    "Version": f"V{idx}",
                    "Run ID": r["run_id"],
                    "Approach": r["approach"],
                    "Model": r["model_name"],
                    "Policy": r["policy_version"],
                    "Precision": f"{ag['precision'] * 100:.2f}%" if ag.get("precision") is not None else "N/A",
                    "Recall": f"{ag['recall'] * 100:.2f}%" if ag.get("recall") is not None else "N/A",
                    "F1": f"{ag['f1'] * 100:.2f}%" if ag.get("f1") is not None else "N/A",
                    "Non-TN Agreement": f"{agr['non_tn_agreement'] * 100:.2f}%" if agr.get("non_tn_agreement") is not None else "N/A",
                    "Tokens": r["total_tokens"],
                    "Time (s)": round(float(r["processing_time_sec"]), 2),
                }
            )
        st.dataframe(pd.DataFrame(hist_rows), use_container_width=True, hide_index=True)

    # ── Anonymous Reports & Submission ZIP Export ─────────────────────────────
    st.divider()
    st.subheader("Reports & Anonymous Submission Package")
    is_locked = locked_human is not None
    if not is_locked:
        st.warning(
            f"Human evaluation is currently UNLOCKED ({len(human_by_jd)}/{len(jds)} JDs reviewed). "
            "Exported files will be clearly labeled PARTIAL until all JDs are locked."
        )

    if st.button("Generate Reports & Anonymous ZIP Package", type="primary"):
        export_dir = BASE_DIR / "outputs" / "submission_package"
        logs = repo.load_run_logs(selected_run["run_id"]) if selected_run else []
        zip_path = export_submission_package(
            export_dir=export_dir,
            jds=jds,
            canonical_skills=canonical_skills,
            human_by_jd=human_by_jd,
            ai_by_jd=ai_by_jd,
            failure_records=saved_failures,
            proposals=saved_proposals,
            evaluation_history=all_runs,
            run_logs=logs,
            policy_version=settings.policy_version,
            human_locked=is_locked,
        )
        st.session_state["last_export_dir"] = str(export_dir)
        st.session_state["last_zip_path"] = str(zip_path)
        st.success("Generated anonymous submission deliverables successfully.")

    last_zip = st.session_state.get("last_zip_path")
    last_dir = st.session_state.get("last_export_dir")
    if last_zip and Path(last_zip).exists() and last_dir:
        d1, d2, d3 = st.columns(3)
        d1.download_button(
            "Download Anonymous submission.zip",
            data=Path(last_zip).read_bytes(),
            file_name="submission.zip",
            mime="application/zip",
            use_container_width=True,
        )
        pdf_path = Path(last_dir) / "report.pdf"
        if pdf_path.exists():
            d2.download_button(
                "Download report.pdf (1-Page)",
                data=pdf_path.read_bytes(),
                file_name="report.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
        lbl_path = Path(last_dir) / "evaluation_labels.csv"
        if lbl_path.exists():
            d3.download_button(
                "Download evaluation_labels.csv",
                data=lbl_path.read_bytes(),
                file_name="evaluation_labels.csv",
                mime="text/csv",
                use_container_width=True,
            )
