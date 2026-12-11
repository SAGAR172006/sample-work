"""Page 3 — Comparison Dashboard & Comparative Benchmarking."""

from __future__ import annotations

from typing import Dict, List, Optional, Set

import pandas as pd
import streamlit as st

from config.settings import get_settings
from evaluation.benchmarking import build_benchmark_rows
from evaluation.comparison import (
    CATEGORY_ORDER,
    compare_human_and_ai_categories,
    compute_agent_vs_human_metrics,
)
from evaluation.metrics import compute_aggregate_metrics
from schemas.evaluation import EvaluationTrack
from storage.repositories import SkillAuditRepository


def _pct(val: Optional[float]) -> str:
    return "N/A" if val is None else f"{val * 100:.2f}%"


def render_comparison_page(repo: SkillAuditRepository) -> None:
    settings = get_settings()
    st.header("3. Comparison & Benchmarking Dashboard")

    active_hash = st.session_state.get("active_dataset_hash")
    if not active_hash:
        st.warning("Load datasets on Page 1 first.")
        return

    loaded = repo.load_dataset(active_hash)
    if not loaded:
        st.error("Dataset not found.")
        return
    _, jds, canonical_skills = loaded
    canonical_set: Set[str] = set(canonical_skills)

    locked_human = repo.get_latest_locked_human_session(active_hash, settings.policy_version)
    if not locked_human:
        st.info("Locked: Submit and lock Human Evaluation on Page 2 to unlock Comparison.")
        return

    runs = [r for r in repo.list_runs(active_hash) if r["status"] == "COMPLETED"]
    if not runs:
        st.info("Locked: Complete at least one AI evaluation run on Page 1 to unlock Comparison.")
        return

    run_map = {
        f"{r['run_id']} | {r['approach']} | {r['model_name']}": r for r in runs
    }
    sel_label = st.selectbox("Select Completed AI Run to Compare", options=list(run_map.keys()))
    sel_run = run_map[sel_label]
    run_id = sel_run["run_id"]

    human_by_jd = repo.load_all_human_decisions(locked_human["session_id"])
    ai_by_jd = repo.load_ai_decisions_by_jd(run_id)

    orig_agg, _ = compute_aggregate_metrics(EvaluationTrack.ORIGINAL_MODEL_VS_HUMAN.value, human_by_jd)
    agent_agg = compute_agent_vs_human_metrics(jds, canonical_set, human_by_jd, ai_by_jd)
    agreement, comp_rows = compare_human_and_ai_categories(human_by_jd, ai_by_jd)

    # Persist metrics snapshot on the run record
    repo.update_run_progress(
        run_id,
        human_version=int(locked_human["version_number"]),
        metrics_dict={
            "original_model": orig_agg.model_dump(),
            "agent_vs_human": agent_agg.model_dump(),
            "agreement": agreement.model_dump(),
        },
    )

    # ── Section A — Original Model Performance ────────────────────────────────
    st.subheader("Section A — Original Model Performance (vs Locked Human Labels)")
    a1, a2, a3, a4, a5, a6 = st.columns(6)
    a1.metric("Precision", _pct(orig_agg.precision))
    a2.metric("Recall", _pct(orig_agg.recall))
    a3.metric("Miss Rate", _pct(orig_agg.miss_rate))
    a4.metric("F1 Score", _pct(orig_agg.f1))
    a5.metric("Exact JD Matches", f"{orig_agg.exact_match_count}/{orig_agg.evaluated_jds}")
    a6.metric("TP / FP / FN / TN", f"{orig_agg.tp}/{orig_agg.fp}/{orig_agg.fn}/{orig_agg.tn}")

    st.caption(
        f"Required-Skill Recall: **{_pct(orig_agg.required_recall)}** ({orig_agg.required_matched}/{orig_agg.required_total}) | "
        f"Preferred-Skill Recall: **{_pct(orig_agg.preferred_recall)}** ({orig_agg.preferred_matched}/{orig_agg.preferred_total})"
    )

    st.divider()

    # ── Section B — Our Multi-Agent AI Performance ────────────────────────────
    st.subheader("Section B — Our Multi-Agent AI Performance (vs Human Reference)")
    b1, b2, b3, b4, b5, b6 = st.columns(6)
    b1.metric("Agent Precision", _pct(agent_agg.precision))
    b2.metric("Agent Recall", _pct(agent_agg.recall))
    b3.metric("Agent F1", _pct(agent_agg.f1))
    b4.metric("4-Cat Agreement", _pct(agreement.four_category_agreement))
    b5.metric("Non-TN Agreement", _pct(agreement.non_tn_agreement))
    disagreements = agreement.total_pairs - agreement.exact_category_matches
    b6.metric("Disagreements", f"{disagreements} / {agreement.total_pairs}")
    st.caption(
        f"Exact JD Match Rate: **{_pct(agent_agg.exact_match_rate)}** ({agent_agg.exact_match_count}/{agent_agg.evaluated_jds}) | "
        f"Accuracy (inflated by TN, secondary only): {_pct(agent_agg.accuracy)}"
    )

    # Visual bar comparison using native Streamlit chart
    chart_df = pd.DataFrame(
        {
            "Metric": ["Precision", "Recall", "F1 Score", "Required Recall", "Preferred Recall"],
            "Original Model": [
                (orig_agg.precision or 0.0) * 100,
                (orig_agg.recall or 0.0) * 100,
                (orig_agg.f1 or 0.0) * 100,
                (orig_agg.required_recall or 0.0) * 100,
                (orig_agg.preferred_recall or 0.0) * 100,
            ],
            "Multi-Agent AI": [
                (agent_agg.precision or 0.0) * 100,
                (agent_agg.recall or 0.0) * 100,
                (agent_agg.f1 or 0.0) * 100,
                (agent_agg.required_recall or 0.0) * 100,
                (agent_agg.preferred_recall or 0.0) * 100,
            ],
        }
    ).set_index("Metric")
    st.bar_chart(chart_df)

    st.divider()

    # ── Section D — 4x4 Confusion Matrix ──────────────────────────────────────
    st.subheader("Section D — Four-Class Confusion Matrix (Human Rows × AI Columns)")
    if agreement.impossible_transitions:
        st.error(f"Impossible category transitions detected: {agreement.impossible_transitions}")
    else:
        st.success("Invariant check passed: zero impossible transitions (TP↔FN or FP↔TN).")

    cm_df = pd.DataFrame(
        [
            {
                "Human \\ AI": h_cat,
                **{a_cat: agreement.confusion_matrix[h_cat][a_cat] for a_cat in CATEGORY_ORDER},
            }
            for h_cat in CATEGORY_ORDER
        ]
    ).set_index("Human \\ AI")
    st.dataframe(cm_df, use_container_width=True)

    st.divider()

    # ── Section C — JD-wise Searchable Comparison ─────────────────────────────
    st.subheader("Section C — JD-Wise Skill Comparison")
    comp_df = pd.DataFrame(comp_rows)
    if not comp_df.empty:
        f1, f2, f3, f4, f5 = st.columns(5)
        jd_filter = f1.multiselect("JD ID", options=sorted(comp_df["jd_id"].unique()))
        skill_filter = f2.text_input("Skill contains").strip().lower()
        h_filter = f3.multiselect("Human Category", options=CATEGORY_ORDER)
        a_filter = f4.multiselect("AI Category", options=CATEGORY_ORDER)
        view_filter = f5.selectbox(
            "Filter",
            options=["All", "Disagreements Only", "Matches Only", "Required Only", "Preferred Only"],
        )

        filtered = comp_df.copy()
        if jd_filter:
            filtered = filtered[filtered["jd_id"].isin(jd_filter)]
        if skill_filter:
            filtered = filtered[filtered["skill"].str.lower().str.contains(skill_filter, na=False)]
        if h_filter:
            filtered = filtered[filtered["human_category"].isin(h_filter)]
        if a_filter:
            filtered = filtered[filtered["ai_category"].isin(a_filter)]
        if view_filter == "Disagreements Only":
            filtered = filtered[~filtered["match"]]
        elif view_filter == "Matches Only":
            filtered = filtered[filtered["match"]]
        elif view_filter == "Required Only":
            filtered = filtered[filtered["human_importance"] == "REQUIRED"]
        elif view_filter == "Preferred Only":
            filtered = filtered[filtered["human_importance"] == "PREFERRED"]

        display_cols = ["jd_id", "skill", "human_category", "ai_category", "match", "human_importance", "evidence"]
        st.dataframe(filtered[display_cols], use_container_width=True, hide_index=True)

    st.divider()

    # ── Section E — Comparative Benchmarking ──────────────────────────────────
    st.subheader("Comparative Benchmarking (4 Evaluation Approaches)")
    latest_by_approach: Dict[str, Dict] = {}
    dec_by_run: Dict[str, Dict] = {}
    for r in runs:
        app_key = r["approach"]
        if app_key not in latest_by_approach:
            latest_by_approach[app_key] = r
            dec_by_run[r["run_id"]] = repo.load_ai_decisions_by_jd(r["run_id"])

    bench_rows = build_benchmark_rows(
        jds=jds,
        canonical_universe=canonical_set,
        human_by_jd=human_by_jd,
        runs_by_approach=latest_by_approach,
        decisions_by_run_id=dec_by_run,
    )
    bench_df = pd.DataFrame(bench_rows)
    for col in ("precision", "recall", "f1", "required_recall", "preferred_recall", "exact_match_rate"):
        bench_df[col] = bench_df[col].apply(lambda v: "NOT RUN" if pd.isna(v) else f"{v * 100:.2f}%")
    st.dataframe(bench_df, use_container_width=True, hide_index=True)
