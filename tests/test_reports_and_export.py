"""Tests for failure analysis, 1-page anonymous PDF report, and export consistency."""

import json
import re
import zipfile

import pandas as pd
import pytest

from agents.failure_analyst import analyze_failures
from agents.improvement_agent import generate_improvement_plan
from evaluation.classifier import build_decisions_for_jd
from evaluation.comparison import compare_human_and_ai_categories
from reports.export import export_submission_package
from schemas.evaluation import JobDescriptionRecord, SkillImportance


def test_export_consistency_one_page_pdf_and_anonymity(tmp_path):
    skills = ["Python", "SQL", "Docker", "Kubernetes", "Java"]
    jds = [
        JobDescriptionRecord(
            jd_id="JD001",
            title="ML Intern",
            company="Nimbus AI Labs",
            description="We need Python and SQL. Docker is a plus, not a must.",
            raw_model_tags=["Python", "Kubernetes", "Leadership"],
            predicted_keys=["Python", "Kubernetes", "Leadership"],
            oov_tags=["Leadership"],
        )
    ]
    human_by_jd = {
        "JD001": build_decisions_for_jd(
            jds[0],
            set(skills),
            {
                "Python": SkillImportance.REQUIRED,
                "SQL": SkillImportance.REQUIRED,
                "Docker": SkillImportance.PREFERRED,
            },
        )
    }
    ai_by_jd = {
        "JD001": build_decisions_for_jd(
            jds[0],
            set(skills),
            {
                "Python": SkillImportance.REQUIRED,
                "SQL": SkillImportance.REQUIRED,
            },
        )
    }

    _, comp_rows = compare_human_and_ai_categories(human_by_jd, ai_by_jd)
    report, _, _ = analyze_failures(jds, human_by_jd, comp_rows)
    plan, _, _ = generate_improvement_plan(report.failure_records, {})

    export_dir = tmp_path / "pkg"
    zip_path = export_submission_package(
        export_dir=export_dir,
        jds=jds,
        canonical_skills=skills,
        human_by_jd=human_by_jd,
        ai_by_jd=ai_by_jd,
        failure_records=report.failure_records,
        proposals=plan.proposals,
        policy_version="1.0.0",
        human_locked=True,
    )

    assert zip_path.exists()
    eval_df = pd.read_csv(export_dir / "evaluation_labels.csv")
    metrics = json.loads((export_dir / "metrics.json").read_text(encoding="utf-8"))

    # Verify aggregate metric counts match exported CSV row counts
    assert int(eval_df["tp_count"].sum()) == metrics["original_model_vs_human"]["tp"]
    assert int(eval_df["fp_count"].sum()) == metrics["original_model_vs_human"]["fp"]
    assert int(eval_df["fn_count"].sum()) == metrics["original_model_vs_human"]["fn"]

    # Verify report.pdf is strictly 1 page and anonymous
    pdf_bytes = (export_dir / "report.pdf").read_bytes()
    page_count = len(re.findall(rb"/Type\s*/Page\b", pdf_bytes))
    assert page_count == 1
    assert b"C:\\Users" not in pdf_bytes
    assert b"@gmail" not in pdf_bytes

    # Verify ZIP contains mandatory files and excludes secrets/git/local state
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        assert "evaluation_labels.csv" in names
        assert "report.pdf" in names
        assert "metrics.json" in names
        assert not any(
            ".git/" in n
            or n == ".env"
            or n.endswith("/.env")
            or n.endswith("ai_handover_state.md")
            for n in names
        )


def test_cannot_export_without_human_labels(tmp_path):
    with pytest.raises(ValueError):
        export_submission_package(
            export_dir=tmp_path / "empty",
            jds=[],
            canonical_skills=["Python"],
            human_by_jd={},
        )
