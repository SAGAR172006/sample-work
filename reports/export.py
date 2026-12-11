"""Anonymous CSV, JSON, Markdown, PDF, and ZIP submission exporter."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Set

import pandas as pd

from evaluation.comparison import compare_human_and_ai_categories, compute_agent_vs_human_metrics
from evaluation.metrics import compute_aggregate_metrics
from reports.report_generator import generate_one_page_report
from schemas.agent_outputs import FailureRecord, ImprovementProposal
from schemas.evaluation import (
    EvaluationTrack,
    JobDescriptionRecord,
    SkillCategory,
    SkillDecision,
    SkillImportance,
)

BASE_DIR = Path(__file__).resolve().parent.parent

EXCLUDED_ZIP_PARTS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    "outputs",
    ".env",
    "ai_handover_state.md",
    "project_report.md",
}


def build_evaluation_labels_df(
    human_by_jd: Dict[str, List[SkillDecision]],
) -> pd.DataFrame:
    """Build mandatory evaluation_labels.csv dataframe (one row per JD)."""
    rows: List[Dict] = []
    for jd_id in sorted(human_by_jd.keys()):
        decs = human_by_jd[jd_id]
        tp_tags = sorted(d.skill_key for d in decs if d.category == SkillCategory.TP)
        fp_tags = sorted(d.skill_key for d in decs if d.category == SkillCategory.FP)
        fn_tags = sorted(d.skill_key for d in decs if d.category == SkillCategory.FN)
        req_tags = sorted(
            d.skill_key
            for d in decs
            if d.category in (SkillCategory.TP, SkillCategory.FN)
            and d.importance == SkillImportance.REQUIRED
        )
        pref_tags = sorted(
            d.skill_key
            for d in decs
            if d.category in (SkillCategory.TP, SkillCategory.FN)
            and d.importance == SkillImportance.PREFERRED
        )
        rows.append(
            {
                "jd_id": jd_id,
                "correct_tags": "; ".join(tp_tags),
                "wrong_tags": "; ".join(fp_tags),
                "missing_tags": "; ".join(fn_tags),
                "required_skills": "; ".join(req_tags),
                "preferred_skills": "; ".join(pref_tags),
                "tp_count": len(tp_tags),
                "fp_count": len(fp_tags),
                "fn_count": len(fn_tags),
            }
        )
    return pd.DataFrame(rows)


def _decisions_to_df(decisions_by_jd: Dict[str, List[SkillDecision]]) -> pd.DataFrame:
    rows: List[Dict] = []
    for jd_id in sorted(decisions_by_jd.keys()):
        for d in decisions_by_jd[jd_id]:
            rows.append(
                {
                    "jd_id": d.jd_id,
                    "skill_key": d.skill_key,
                    "raw_predicted_tag": d.raw_predicted_tag or "",
                    "is_oov": d.is_oov,
                    "category": d.category.value,
                    "importance": d.importance.value,
                    "evidence": d.evidence,
                    "notes": d.notes,
                }
            )
    return pd.DataFrame(rows)


def export_submission_package(
    export_dir: Path,
    jds: List[JobDescriptionRecord],
    canonical_skills: List[str],
    human_by_jd: Dict[str, List[SkillDecision]],
    ai_by_jd: Optional[Dict[str, List[SkillDecision]]] = None,
    failure_records: Optional[List[FailureRecord]] = None,
    proposals: Optional[List[ImprovementProposal]] = None,
    evaluation_history: Optional[List[Dict]] = None,
    run_logs: Optional[List[Dict]] = None,
    policy_version: str = "1.0.0",
    human_locked: bool = False,
) -> Path:
    """Export all mandatory deliverables, supporting evidence, and anonymous submission.zip."""
    if not human_by_jd:
        raise ValueError("Cannot export report until valid human evaluation results exist.")

    export_dir.mkdir(parents=True, exist_ok=True)
    ai_by_jd = ai_by_jd or {}
    failure_records = failure_records or []
    proposals = proposals or []
    evaluation_history = evaluation_history or []
    run_logs = run_logs or []

    is_partial = (len(human_by_jd) < len(jds)) or (not human_locked)
    canonical_set: Set[str] = set(canonical_skills)

    # 1. evaluation_labels.csv & human_labels.csv
    eval_df = build_evaluation_labels_df(human_by_jd)
    eval_df.to_csv(export_dir / "evaluation_labels.csv", index=False, encoding="utf-8")
    _decisions_to_df(human_by_jd).to_csv(export_dir / "human_labels.csv", index=False, encoding="utf-8")

    # 2. ai_labels.csv & comparison.csv
    _decisions_to_df(ai_by_jd).to_csv(export_dir / "ai_labels.csv", index=False, encoding="utf-8")

    orig_metrics, orig_per_jd = compute_aggregate_metrics(
        EvaluationTrack.ORIGINAL_MODEL_VS_HUMAN.value, human_by_jd
    )
    agent_metrics = None
    agreement = None
    comparison_rows: List[Dict] = []

    if ai_by_jd:
        agreement, comparison_rows = compare_human_and_ai_categories(human_by_jd, ai_by_jd)
        agent_metrics = compute_agent_vs_human_metrics(jds, canonical_set, human_by_jd, ai_by_jd)

    pd.DataFrame(comparison_rows).to_csv(export_dir / "comparison.csv", index=False, encoding="utf-8")

    # 3. metrics.json
    metrics_payload = {
        "status": "PARTIAL" if is_partial else "COMPLETE",
        "reviewed_jds": len(human_by_jd),
        "total_jds": len(jds),
        "human_locked": human_locked,
        "policy_version": policy_version,
        "original_model_vs_human": orig_metrics.model_dump(),
        "original_model_per_jd": [s.model_dump() for s in orig_per_jd],
        "multi_agent_vs_human": agent_metrics.model_dump() if agent_metrics else None,
        "human_ai_agreement": agreement.model_dump() if agreement else None,
    }
    (export_dir / "metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )

    # 4. failure_analysis.csv
    fail_rows = [r.model_dump() for r in failure_records]
    pd.DataFrame(fail_rows).to_csv(export_dir / "failure_analysis.csv", index=False, encoding="utf-8")

    # 5. improvement_plan.md
    plan_lines = [
        "# SkillAudit AI — Improvement Plan",
        f"- Status: {'PARTIAL' if is_partial else 'COMPLETE'} ({len(human_by_jd)}/{len(jds)} JDs reviewed)",
        "",
    ]
    for idx, prop in enumerate(proposals, start=1):
        plan_lines.extend(
            [
                f"## {idx}. {prop.title} [{prop.status}]",
                f"- **Component:** `{prop.target_component}` | **Priority:** {prop.priority}",
                f"- **Rationale:** {prop.rationale}",
                f"- **Proposed Change:** {prop.proposed_change}",
                f"- **Success Criteria:** {prop.success_criteria}",
                f"- **Regression Tests:** {', '.join(prop.regression_tests)}",
                "",
            ]
        )
    (export_dir / "improvement_plan.md").write_text("\n".join(plan_lines), encoding="utf-8")

    # 6. evaluation_history.json & run_logs.json
    (export_dir / "evaluation_history.json").write_text(
        json.dumps(evaluation_history, indent=2), encoding="utf-8"
    )
    (export_dir / "run_logs.json").write_text(
        json.dumps(run_logs, indent=2), encoding="utf-8"
    )

    # 7. report.pdf (1 page, anonymous)
    generate_one_page_report(
        output_path=export_dir / "report.pdf",
        original_metrics=orig_metrics,
        agent_metrics=agent_metrics,
        failure_records=failure_records,
        proposals=proposals,
        policy_version=policy_version,
        total_jds_in_dataset=len(jds),
        is_partial=is_partial,
    )

    # 8. Package anonymous submission.zip
    zip_path = export_dir / "submission.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        # Add generated deliverables at root of submission package
        for fname in (
            "evaluation_labels.csv",
            "report.pdf",
            "human_labels.csv",
            "ai_labels.csv",
            "comparison.csv",
            "metrics.json",
            "failure_analysis.csv",
            "improvement_plan.md",
            "evaluation_history.json",
            "run_logs.json",
        ):
            fpath = export_dir / fname
            if fpath.exists():
                zf.write(fpath, arcname=fname)

        # Add source code and project docs anonymously (no .git, .env, .venv, outputs, personal files)
        for path in BASE_DIR.rglob("*"):
            if not path.is_file():
                continue
            rel = path.relative_to(BASE_DIR)
            if any(part in EXCLUDED_ZIP_PARTS for part in rel.parts):
                continue
            if path.suffix in (".pyc", ".db", ".sqlite", ".sqlite3"):
                continue
            zf.write(path, arcname=f"source/{rel.as_posix()}")

    return zip_path
