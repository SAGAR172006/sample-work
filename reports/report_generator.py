"""One-page anonymous PDF report generator using ReportLab."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from schemas.agent_outputs import FailureRecord, ImprovementProposal
from schemas.evaluation import AggregateMetrics


def _fmt_pct(val: Optional[float]) -> str:
    if val is None:
        return "N/A (0 denom)"
    return f"{val * 100:.2f}%"


def _build_top_failure_patterns(
    failure_records: List[FailureRecord],
) -> List[Dict[str, str]]:
    """Group original-model failure records into top 3 patterns with 2-3 JD examples."""
    orig = [r for r in failure_records if r.track == "ORIGINAL_MODEL"]
    grouped: Dict[str, List[FailureRecord]] = {}
    for r in orig:
        grouped.setdefault(r.error_category.value, []).append(r)

    ranked = sorted(grouped.items(), key=lambda kv: len(kv[1]), reverse=True)[:3]
    out: List[Dict[str, str]] = []
    for cat, recs in ranked:
        seen_jds = []
        examples = []
        for r in recs:
            if r.jd_id not in seen_jds:
                seen_jds.append(r.jd_id)
                examples.append(f"{r.jd_id} ({r.skill})")
            if len(examples) >= 3:
                break
        out.append(
            {
                "pattern": cat.replace("_", " ").title(),
                "count": str(len(recs)),
                "examples": ", ".join(examples),
            }
        )
    while len(out) < 3:
        out.append(
            {
                "pattern": "No additional failure pattern observed",
                "count": "0",
                "examples": "N/A",
            }
        )
    return out


def generate_one_page_report(
    output_path: Path,
    original_metrics: AggregateMetrics,
    agent_metrics: Optional[AggregateMetrics],
    failure_records: List[FailureRecord],
    proposals: List[ImprovementProposal],
    policy_version: str = "1.0.0",
    total_jds_in_dataset: int = 50,
    is_partial: bool = False,
) -> Path:
    """Generate a strictly one-page, metadata-anonymous evaluation report PDF."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=letter,
        leftMargin=0.45 * inch,
        rightMargin=0.45 * inch,
        topMargin=0.4 * inch,
        bottomMargin=0.35 * inch,
        title="SkillAudit AI Evaluation Report",
        author="",
        subject="",
        creator="SkillAudit AI",
    )

    base = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "SATitle",
        parent=base["Heading1"],
        fontSize=13,
        leading=15,
        spaceAfter=3,
        textColor=colors.HexColor("#0F172A"),
    )
    h2_style = ParagraphStyle(
        "SAH2",
        parent=base["Heading2"],
        fontSize=9.2,
        leading=11,
        spaceBefore=5,
        spaceAfter=2,
        textColor=colors.HexColor("#1E3A8A"),
    )
    body_style = ParagraphStyle(
        "SABody",
        parent=base["Normal"],
        fontSize=8.0,
        leading=10.2,
        spaceAfter=2,
    )

    status_tag = (
        f"PARTIAL EVALUATION ({original_metrics.evaluated_jds}/{total_jds_in_dataset} JDs reviewed)"
        if is_partial
        else f"COMPLETE EVALUATION ({original_metrics.evaluated_jds}/{total_jds_in_dataset} JDs reviewed)"
    )

    story = [
        Paragraph(f"SkillAudit AI — Skill-Tag Evaluation Report ({status_tag})", title_style),
        Paragraph(
            f"<b>Policy Version:</b> {policy_version} | <b>Evaluated Descriptions:</b> {original_metrics.evaluated_jds} "
            f"| <b>Exact JD Matches:</b> {original_metrics.exact_match_count}/{original_metrics.evaluated_jds}",
            body_style,
        ),
        Paragraph("1. Evaluation Methodology & Synonym / Optional-Skill Policy", h2_style),
        Paragraph(
            "Each job description (JD) is evaluated against a frozen 54-skill canonical vocabulary (skill-list.csv) "
            "using deterministic set algebra: TP = P &amp; H, FP = P - H, FN = H - P, TN = U - (P | H). "
            "Both explicitly required skills (REQUIRED) and bonus/nice-to-have skills (PREFERRED) are included. "
            "Unambiguous synonyms/spellings (JS->JavaScript, Node->Node.js, ML->Machine Learning, Excel->Microsoft Excel, "
            "Postgres->PostgreSQL, Financial Modeling->Financial Modelling) are normalized; distinct skills (Java vs JavaScript, "
            "generic API vs REST APIs) are not conflated; out-of-vocabulary tags are preserved as FPs; company/title-only "
            "inferences are excluded. Human labeling and LangGraph AI extraction/verification remain strictly isolated until lock.",
            body_style,
        ),
        Paragraph("2. Quantitative Results (Micro-Averaged Global Metrics)", h2_style),
    ]

    table_data = [
        ["Evaluation Track", "TP", "FP", "FN", "TN", "Precision", "Recall", "Miss Rate", "F1 Score"],
        [
            "Original Model vs Human",
            str(original_metrics.tp),
            str(original_metrics.fp),
            str(original_metrics.fn),
            str(original_metrics.tn),
            _fmt_pct(original_metrics.precision),
            _fmt_pct(original_metrics.recall),
            _fmt_pct(original_metrics.miss_rate),
            _fmt_pct(original_metrics.f1),
        ],
    ]
    if agent_metrics is not None:
        table_data.append(
            [
                "Multi-Agent AI vs Human",
                str(agent_metrics.tp),
                str(agent_metrics.fp),
                str(agent_metrics.fn),
                str(agent_metrics.tn),
                _fmt_pct(agent_metrics.precision),
                _fmt_pct(agent_metrics.recall),
                _fmt_pct(agent_metrics.miss_rate),
                _fmt_pct(agent_metrics.f1),
            ]
        )

    tbl = Table(
        table_data,
        colWidths=[1.65 * inch, 0.42 * inch, 0.42 * inch, 0.42 * inch, 0.48 * inch, 0.85 * inch, 0.85 * inch, 0.85 * inch, 0.85 * inch],
    )
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                ("LEADING", (0, 0), (-1, -1), 9.0),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#F8FAFC"), colors.white]),
            ]
        )
    )
    story.append(tbl)
    story.append(
        Paragraph(
            f"<b>Breakdown:</b> Required-Skill Recall = {_fmt_pct(original_metrics.required_recall)} "
            f"({original_metrics.required_matched}/{original_metrics.required_total}) | "
            f"Preferred-Skill Recall = {_fmt_pct(original_metrics.preferred_recall)} "
            f"({original_metrics.preferred_matched}/{original_metrics.preferred_total}).",
            body_style,
        )
    )

    story.append(Paragraph("3. Top Three Original-Model Failure Patterns & JD Examples", h2_style))
    patterns = _build_top_failure_patterns(failure_records)
    for idx, pat in enumerate(patterns, start=1):
        story.append(
            Paragraph(
                f"<b>Pattern {idx}: {pat['pattern']}</b> ({pat['count']} errors) — Examples: {pat['examples']}.",
                body_style,
            )
        )

    story.append(Paragraph("4. Prioritized Improvement & Evaluation Plan", h2_style))
    if proposals:
        top = proposals[0]
        imp_text = (
            f"<b>Priority Fix ({top.target_component}): {top.title}</b> — {top.proposed_change} "
            f"<b>Evaluation Protocol:</b> {top.success_criteria} Verified against the locked human baseline "
            f"under Policy v{policy_version} via micro-averaged Precision, Recall, Miss Rate, and Non-TN Agreement."
        )
    else:
        imp_text = (
            "<b>Priority Fix:</b> Enforce canonical vocabulary filtering and explicit preferred-skill clause extraction "
            "with verbatim JD evidence verification. <b>Evaluation Protocol:</b> Retest against locked human labels "
            "and measure Precision, Miss Rate, and Preferred-Skill Recall."
        )
    story.append(Paragraph(imp_text, body_style))

    story.append(Paragraph("5. Concise AI Usage Disclosure", h2_style))
    story.append(
        Paragraph(
            "An AI coding assistant drafted the modular Python/Streamlit/LangGraph codebase, Pydantic schemas, "
            "RAG retriever, and automated pytest suite; all deterministic classification logic, frozen synonym rules, "
            "human reference labels, and exported metrics were reviewed and validated using deterministic tests and "
            "human evaluation controls (details in AI_USAGE.md).",
            body_style,
        )
    )
    story.append(Spacer(1, 2))

    doc.build(story)
    return output_path
