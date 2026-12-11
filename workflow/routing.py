"""Conditional routing logic for the LangGraph skill evaluation workflow."""

from __future__ import annotations

from workflow.state import SkillEvalGraphState


def route_after_verification(state: SkillEvalGraphState) -> str:
    """Decide whether to reconcile disagreements or finalize deterministic classification."""
    verifier_out = state.get("verifier_output") or {}
    attempt = int(state.get("reconciliation_attempt", 0))
    max_attempts = int(state.get("max_reconciliation_attempts", 2))

    needs_recon = bool(verifier_out.get("requires_reconciliation", False))
    if needs_recon and attempt < max_attempts:
        return "reconcile"
    return "finalize"
