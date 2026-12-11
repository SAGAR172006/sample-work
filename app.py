"""SkillAudit AI — Streamlit Main Entry Point."""

from __future__ import annotations

import streamlit as st

from config.settings import get_settings
from storage.database import init_db
from storage.repositories import SkillAuditRepository
from ui.comparison import render_comparison_page
from ui.failure_analysis import render_failure_analysis_page
from ui.human_evaluation import render_human_evaluation_page
from ui.setup import render_setup_page


def main() -> None:
    st.set_page_config(
        page_title="SkillAudit AI",
        page_icon="🔍",
        layout="wide",
    )

    settings = get_settings()
    init_db(settings.sqlite_db_path)
    repo = SkillAuditRepository(settings.sqlite_db_path)

    st.sidebar.title("SkillAudit AI")
    st.sidebar.caption(
        f"Explainable Human-in-the-Loop Skill Evaluation | Policy v{settings.policy_version}"
    )

    page = st.sidebar.radio(
        "Navigation",
        options=[
            "1. Setup & AI Evaluation",
            "2. Human Evaluation",
            "3. Comparison & Benchmarking",
            "4. Failure Analysis & Export",
        ],
    )

    # Sidebar live status indicator
    active_hash = st.session_state.get("active_dataset_hash")
    if active_hash:
        loaded = repo.load_dataset(active_hash)
        if loaded:
            val, jds, _ = loaded
            sess = repo.get_or_create_human_session(active_hash, settings.policy_version)
            comp_map = repo.get_human_completion_map(sess["session_id"])
            done_cnt = sum(1 for j in jds if comp_map.get(j.jd_id, False))
            st.sidebar.divider()
            st.sidebar.markdown(f"**Dataset:** `{active_hash}`")
            st.sidebar.markdown(f"**Human Review:** {done_cnt}/{len(jds)} ({sess['status']})")
            runs = repo.list_runs(active_hash)
            if runs:
                latest = runs[0]
                st.sidebar.markdown(
                    f"**Latest AI Run:** `{latest['approach']}` ({latest['status']} {latest['completed_jds']}/{latest['total_jds']})"
                )

    if page == "1. Setup & AI Evaluation":
        render_setup_page(repo)
    elif page == "2. Human Evaluation":
        render_human_evaluation_page(repo)
    elif page == "3. Comparison & Benchmarking":
        render_comparison_page(repo)
    elif page == "4. Failure Analysis & Export":
        render_failure_analysis_page(repo)


if __name__ == "__main__":
    main()
