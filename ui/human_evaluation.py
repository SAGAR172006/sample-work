"""Page 2 — Human Evaluation Interface (Independent Ground Truth Labeling)."""

from __future__ import annotations

from typing import Dict, List, Set

import streamlit as st

from config.settings import get_settings
from evaluation.classifier import build_decisions_for_jd
from schemas.evaluation import JobDescriptionRecord, SkillCategory, SkillImportance
from storage.repositories import SkillAuditRepository


def _get_predicted_key_maps(jd: JobDescriptionRecord) -> tuple[List[str], List[str], Dict[str, Dict]]:
    """Return (valid_canonical_pred_keys, oov_pred_keys, metadata_by_key)."""
    valid_preds: List[str] = []
    oov_preds: List[str] = []
    meta: Dict[str, Dict] = {}

    for nt in jd.normalized_tags:
        key = nt.canonical_skill if nt.is_canonical and nt.canonical_skill else nt.raw_tag
        if key in meta:
            continue
        meta[key] = {
            "raw_tag": nt.raw_tag,
            "is_oov": nt.is_oov,
            "method": nt.normalization_method,
            "ambiguous_candidate": nt.ambiguous_candidate,
            "ambiguous_reason": nt.ambiguous_reason,
        }
        if nt.is_oov:
            oov_preds.append(key)
        else:
            valid_preds.append(key)
    return valid_preds, oov_preds, meta


def _compute_jd_completeness(
    jd: JobDescriptionRecord,
    canonical_skills: List[str],
    decisions_map: Dict[str, Dict],
) -> tuple[bool, int, int]:
    """Check whether every canonical skill and OOV prediction has a valid category."""
    valid_preds, oov_preds, _ = _get_predicted_key_maps(jd)
    all_keys = list(canonical_skills) + [k for k in oov_preds if k not in set(canonical_skills)]
    accounted = 0
    for k in all_keys:
        cat = decisions_map.get(k, {}).get("category", "UNCLASSIFIED")
        if cat in ("TP", "FP", "FN", "TN"):
            accounted += 1
    return accounted == len(all_keys), accounted, len(all_keys)


def render_human_evaluation_page(repo: SkillAuditRepository) -> None:
    settings = get_settings()
    active_hash = st.session_state.get("active_dataset_hash")
    if not active_hash:
        st.warning("Load datasets on Page 1 (Setup) before starting Human Evaluation.")
        return

    loaded = repo.load_dataset(active_hash)
    if not loaded:
        st.error("Active dataset not found.")
        return
    _, jds, canonical_skills = loaded

    session = repo.get_or_create_human_session(active_hash, settings.policy_version)
    session_id = session["session_id"]
    is_locked = session["status"] == "LOCKED"
    completion_map = repo.get_human_completion_map(session_id)
    completed_count = sum(1 for j in jds if completion_map.get(j.jd_id, False))

    # ── Top Header & Lock Status ───────────────────────────────────────────────
    h1, h2 = st.columns([3, 1])
    with h1:
        st.header(f"Human Evaluation — Progress: {completed_count} / {len(jds)}")
        st.caption(
            f"Session `{session_id}` | Version `v{session['version_number']}` | "
            f"Status: **{session['status']}** | Policy `v{session['policy_version']}`"
        )
    with h2:
        if not is_locked:
            blind_val = st.toggle(
                "Blind Labeling Mode",
                value=bool(session["blind_mode"]),
                help="Hide original model predictions while selecting expected skills; Python derives TP/FP/FN/TN after reveal.",
            )
            if blind_val != bool(session["blind_mode"]):
                repo.set_human_blind_mode(session_id, blind_val)
                st.rerun()

    if is_locked:
        st.success(
            f"Human evaluation v{session['version_number']} is LOCKED (immutable baseline preserved). "
            "Comparison & Failure Analysis pages are now unlocked."
        )
        with st.expander("Create New Human Label Version (Correction Workflow)"):
            reason = st.text_input("Recorded reason for modifying locked baseline:")
            if st.button("Create Editable v" + str(int(session["version_number"]) + 1)):
                if not reason.strip():
                    st.error("A recorded reason is required.")
                else:
                    repo.create_new_human_version(session_id, reason.strip())
                    st.rerun()

    # ── JD Navigation ──────────────────────────────────────────────────────────
    if "human_jd_index" not in st.session_state:
        st.session_state["human_jd_index"] = 0
    idx = max(0, min(len(jds) - 1, int(st.session_state["human_jd_index"])))

    nav1, nav2, nav3 = st.columns([1, 2, 1])
    if nav1.button("⬅ Previous", disabled=idx == 0, use_container_width=True):
        st.session_state["human_jd_index"] = idx - 1
        st.rerun()

    jd_labels = [
        f"{'✓' if completion_map.get(j.jd_id) else '○'} {j.jd_id} — {j.title} ({j.company})"
        for j in jds
    ]
    selected_idx = nav2.selectbox(
        "Jump to JD",
        options=list(range(len(jds))),
        index=idx,
        format_func=lambda i: jd_labels[i],
        label_visibility="collapsed",
    )
    if selected_idx != idx:
        st.session_state["human_jd_index"] = selected_idx
        st.rerun()

    if nav3.button("Next ➡", disabled=idx >= len(jds) - 1, use_container_width=True):
        st.session_state["human_jd_index"] = idx + 1
        st.rerun()

    jd = jds[idx]
    valid_preds, oov_preds, pred_meta = _get_predicted_key_maps(jd)
    predicted_set = set(valid_preds) | set(oov_preds)
    unpredicted_canon = [s for s in canonical_skills if s not in set(valid_preds)]

    saved_map, jd_status = repo.load_human_jd_state(session_id, jd.jd_id)

    # Ensure deterministic policy violations (OOV tags) are clearly seeded as FP
    decisions_map: Dict[str, Dict] = {}
    for k in canonical_skills:
        existing = saved_map.get(k)
        decisions_map[k] = dict(existing) if existing else {
            "skill_key": k,
            "raw_predicted_tag": pred_meta.get(k, {}).get("raw_tag", ""),
            "is_oov": False,
            "category": "UNCLASSIFIED",
            "importance": "NONE",
            "evidence": "",
            "notes": "",
            "reviewed": False,
        }
    for oov_k in oov_preds:
        existing = saved_map.get(oov_k)
        decisions_map[oov_k] = dict(existing) if existing else {
            "skill_key": oov_k,
            "raw_predicted_tag": oov_k,
            "is_oov": True,
            "category": "FP",
            "importance": "NONE",
            "evidence": "Out-of-vocabulary policy violation (Rule 12 -> FP)",
            "notes": pred_meta[oov_k].get("ambiguous_reason") or "Absent from approved skill list",
            "reviewed": True,
        }

    # ── JD Details Panel ───────────────────────────────────────────────────────
    st.markdown(f"### `{jd.jd_id}` — {jd.title} · *{jd.company}*")
    st.info(jd.description)

    blind_mode = bool(session["blind_mode"]) and not is_locked
    blind_revealed = bool(jd_status.get("blind_revealed", 0))

    if blind_mode and not blind_revealed:
        st.warning("Blind Mode Active: Original model tags are hidden until you submit expected skills.")
        search_q = st.text_input("Search Canonical Skills", key=f"blind_search_{jd.jd_id}").strip().lower()
        filtered_vocab = [s for s in canonical_skills if not search_q or search_q in s.lower()]
        current_expected = [
            k for k, v in decisions_map.items() if not v["is_oov"] and v["category"] in ("TP", "FN")
        ]
        selected_expected = st.multiselect(
            "Select all skills relevant to this JD (Required or Preferred)",
            options=canonical_skills,
            default=current_expected,
            key=f"blind_sel_{session_id}_{jd.jd_id}",
        )
        if search_q:
            st.caption(f"Matching skills in vocabulary: {', '.join(filtered_vocab) or 'None'}")

        imp_map: Dict[str, SkillImportance] = {}
        ev_map: Dict[str, str] = {}
        for sk in selected_expected:
            c1, c2 = st.columns([1, 2])
            imp_str = c1.selectbox(
                f"{sk} Importance",
                ["REQUIRED", "PREFERRED"],
                index=0 if decisions_map[sk]["importance"] != "PREFERRED" else 1,
                key=f"blind_imp_{session_id}_{jd.jd_id}_{sk}",
            )
            ev_str = c2.text_input(
                f"{sk} Evidence (optional)",
                value=decisions_map[sk]["evidence"],
                key=f"blind_ev_{session_id}_{jd.jd_id}_{sk}",
            )
            imp_map[sk] = SkillImportance(imp_str)
            ev_map[sk] = ev_str

        if st.button("Reveal Model Tags & Derive 4 Categories", type="primary"):
            derived = build_decisions_for_jd(
                jd=jd,
                canonical_universe=set(canonical_skills),
                relevant_importance=imp_map,
                evidence_map=ev_map,
            )
            payload = [
                {
                    "skill_key": d.skill_key,
                    "raw_predicted_tag": d.raw_predicted_tag or "",
                    "is_oov": d.is_oov,
                    "category": d.category.value,
                    "importance": d.importance.value,
                    "evidence": d.evidence,
                    "notes": d.notes,
                    "reviewed": True,
                }
                for d in derived
            ]
            repo.save_human_jd_decisions(
                session_id=session_id,
                jd_id=jd.jd_id,
                decisions=payload,
                bulk_tn_confirmed=True,
                blind_revealed=True,
                is_complete=True,
            )
            st.rerun()
        return

    # ── Original Model Tags Display ────────────────────────────────────────────
    st.markdown("**Original Model Tags (Raw → Normalized):**")
    tag_badges = []
    for k in valid_preds + oov_preds:
        m = pred_meta[k]
        if m["is_oov"]:
            if m["method"] == "ambiguous_oov":
                tag_badges.append(f"⚠ `{m['raw_tag']}` [AMBIGUOUS OOV → FP | candidate: {m['ambiguous_candidate']}]")
            else:
                tag_badges.append(f"🚫 `{m['raw_tag']}` [OOV → FP]")
        elif m["raw_tag"] != k:
            tag_badges.append(f"`{m['raw_tag']}` → **{k}** ({m['method']})")
        else:
            tag_badges.append(f"**{k}**")
    st.markdown(" · ".join(tag_badges) if tag_badges else "_No model tags predicted._")

    if jd.duplicate_tags_removed:
        st.caption(f"Deduplicated repeated predictions: {', '.join(jd.duplicate_tags_removed)}")

    # ── Searchable Four-Category Sorting Panels ────────────────────────────────
    search_text = st.text_input(
        "Search Skills (filters options across panels and displays matching canonical skills)",
        key=f"search_{session_id}_{jd.jd_id}",
    ).strip().lower()

    def _matches(label: str) -> bool:
        return not search_text or search_text in label.lower()

    current_tp = [k for k in valid_preds if decisions_map[k]["category"] == "TP"]
    current_fp = [k for k in valid_preds + oov_preds if decisions_map[k]["category"] == "FP"]
    current_fn = [k for k in unpredicted_canon if decisions_map[k]["category"] == "FN"]
    current_tn = [k for k in unpredicted_canon if decisions_map[k]["category"] == "TN"]

    tp_key = f"ms_tp_{session_id}_{jd.jd_id}"
    fp_key = f"ms_fp_{session_id}_{jd.jd_id}"
    fn_key = f"ms_fn_{session_id}_{jd.jd_id}"
    tn_key = f"ms_tn_{session_id}_{jd.jd_id}"
    sync_key = f"pending_sync_{session_id}_{jd.jd_id}"

    # Apply any pending widget synchronization BEFORE instantiating multiselects
    pending_sync = st.session_state.pop(sync_key, None)
    if isinstance(pending_sync, dict):
        for w_key, w_val in pending_sync.items():
            if w_val is None:
                st.session_state.pop(w_key, None)
            else:
                st.session_state[w_key] = w_val

    col_tp, col_fp = st.columns(2)
    with col_tp:
        st.subheader("TP — Correct (Valid Predicted)")
        tp_options = [k for k in valid_preds if _matches(k) or k in current_tp]
        new_tp = st.multiselect(
            "Select TP skills",
            options=tp_options,
            default=current_tp,
            disabled=is_locked,
            key=f"ms_tp_{session_id}_{jd.jd_id}",
        )

    with col_fp:
        st.subheader("FP — Wrong (Predicted & OOV)")
        # OOV tags are enforced as FP by policy
        fp_valid_options = [k for k in valid_preds if _matches(k) or k in current_fp]
        current_fp_valid = [k for k in current_fp if k in valid_preds]
        new_fp_valid = st.multiselect(
            "Select FP from valid predicted skills",
            options=fp_valid_options,
            default=current_fp_valid,
            disabled=is_locked,
            key=f"ms_fp_{session_id}_{jd.jd_id}",
        )
        if oov_preds:
            st.caption(f"Policy-enforced OOV FPs: {', '.join(oov_preds)}")

    col_fn, col_tn = st.columns(2)
    with col_fn:
        st.subheader("FN — Missing (Unpredicted Relevant)")
        fn_options = [k for k in unpredicted_canon if _matches(k) or k in current_fn]
        new_fn = st.multiselect(
            "Select FN skills",
            options=fn_options,
            default=current_fn,
            disabled=is_locked,
            key=f"ms_fn_{session_id}_{jd.jd_id}",
        )

    with col_tn:
        st.subheader("TN — Not Relevant (Unpredicted)")
        tn_options = [k for k in unpredicted_canon if _matches(k) or k in current_tn]
        new_tn = st.multiselect(
            "Select TN skills",
            options=tn_options,
            default=current_tn,
            disabled=is_locked,
            key=f"ms_tn_{session_id}_{jd.jd_id}",
        )

    # Resolve category conflicts cleanly (whichever panel changed most recently wins)
    tp_set: Set[str] = set(new_tp)
    fp_valid_set: Set[str] = set(new_fp_valid)
    fn_set: Set[str] = set(new_fn)
    tn_set: Set[str] = set(new_tn)

    sync_payload: Dict[str, object] = {}
    both_pred = tp_set & fp_valid_set
    if both_pred:
        for k in both_pred:
            if k in current_tp:
                tp_set.discard(k)
            else:
                fp_valid_set.discard(k)
        sync_payload[tp_key] = [k for k in valid_preds if k in tp_set]
        sync_payload[fp_key] = [k for k in valid_preds if k in fp_valid_set]

    both_unpred = fn_set & tn_set
    if both_unpred:
        for k in both_unpred:
            if k in current_fn:
                fn_set.discard(k)
            else:
                tn_set.discard(k)
        sync_payload[fn_key] = [k for k in unpredicted_canon if k in fn_set]
        sync_payload[tn_key] = [k for k in unpredicted_canon if k in tn_set]

    # ── Required / Preferred & Optional Evidence/Notes for Relevant (TP & FN) ──
    relevant_skills = sorted(tp_set | fn_set)
    if relevant_skills:
        st.subheader("Required / Preferred & Supporting Evidence (TP & FN)")
        for sk in relevant_skills:
            c1, c2, c3 = st.columns([1.2, 2, 1.5])
            cur_imp = decisions_map[sk]["importance"]
            imp_choice = c1.selectbox(
                f"{sk}",
                options=["REQUIRED", "PREFERRED"],
                index=1 if cur_imp == "PREFERRED" else 0,
                disabled=is_locked,
                key=f"imp_{session_id}_{jd.jd_id}_{sk}",
            )
            ev_val = c2.text_input(
                f"Evidence ({sk})",
                value=decisions_map[sk]["evidence"],
                disabled=is_locked,
                key=f"ev_{session_id}_{jd.jd_id}_{sk}",
            )
            note_val = c3.text_input(
                f"Notes ({sk})",
                value=decisions_map[sk]["notes"],
                disabled=is_locked,
                key=f"note_{session_id}_{jd.jd_id}_{sk}",
            )
            decisions_map[sk]["importance"] = imp_choice
            decisions_map[sk]["evidence"] = ev_val
            decisions_map[sk]["notes"] = note_val

    # Update categories in decisions_map
    for k in valid_preds:
        if k in tp_set:
            decisions_map[k]["category"] = "TP"
            decisions_map[k]["reviewed"] = True
        elif k in fp_valid_set:
            decisions_map[k]["category"] = "FP"
            decisions_map[k]["importance"] = "NONE"
            decisions_map[k]["reviewed"] = True
        else:
            decisions_map[k]["category"] = "UNCLASSIFIED"
            decisions_map[k]["importance"] = "NONE"
            decisions_map[k]["reviewed"] = False

    for k in unpredicted_canon:
        if k in fn_set:
            decisions_map[k]["category"] = "FN"
            decisions_map[k]["reviewed"] = True
        elif k in tn_set:
            decisions_map[k]["category"] = "TN"
            decisions_map[k]["importance"] = "NONE"
            decisions_map[k]["reviewed"] = True
        else:
            decisions_map[k]["category"] = "UNCLASSIFIED"
            decisions_map[k]["importance"] = "NONE"
            decisions_map[k]["reviewed"] = False

    remaining_unpred = [k for k in unpredicted_canon if decisions_map[k]["category"] == "UNCLASSIFIED"]
    remaining_pred = [k for k in valid_preds if decisions_map[k]["category"] == "UNCLASSIFIED"]

    if sync_payload:
        is_comp, _, _ = _compute_jd_completeness(jd, canonical_skills, decisions_map)
        repo.save_human_jd_decisions(
            session_id=session_id,
            jd_id=jd.jd_id,
            decisions=list(decisions_map.values()),
            bulk_tn_confirmed=bool(jd_status.get("bulk_tn_confirmed", 0)),
            blind_revealed=blind_revealed,
            is_complete=is_comp,
        )
        st.session_state[sync_key] = sync_payload
        st.rerun()

    st.caption(
        f"Unclassified predicted skills: **{len(remaining_pred)}** | "
        f"Remaining unpredicted skills: **{len(remaining_unpred)}**"
    )

    # ── Explicit Bulk TN Confirmation & Undo ───────────────────────────────────
    if not is_locked:
        bcol1, bcol2 = st.columns([2, 1])
        confirm_reviewed = bcol1.checkbox(
            f"I confirm I have reviewed all {len(remaining_unpred)} remaining unpredicted skills and none apply to {jd.jd_id}.",
            value=bool(jd_status.get("bulk_tn_confirmed", 0)),
            key=f"chk_bulk_tn_{session_id}_{jd.jd_id}",
        )
        if bcol1.button(
            "Mark remaining reviewed skills as TN",
            disabled=not confirm_reviewed or len(remaining_unpred) == 0,
        ):
            for k in remaining_unpred:
                decisions_map[k]["category"] = "TN"
                decisions_map[k]["importance"] = "NONE"
                decisions_map[k]["reviewed"] = True
            is_comp, _, _ = _compute_jd_completeness(jd, canonical_skills, decisions_map)
            repo.save_human_jd_decisions(
                session_id=session_id,
                jd_id=jd.jd_id,
                decisions=list(decisions_map.values()),
                bulk_tn_confirmed=True,
                blind_revealed=blind_revealed,
                is_complete=is_comp,
            )
            st.session_state[sync_key] = {tp_key: None, fp_key: None, fn_key: None, tn_key: None}
            st.rerun()

        if bcol2.button(
            "Undo Bulk TN",
            disabled=not bool(jd_status.get("bulk_tn_confirmed", 0)),
        ):
            for k in unpredicted_canon:
                if decisions_map[k]["category"] == "TN":
                    decisions_map[k]["category"] = "UNCLASSIFIED"
                    decisions_map[k]["reviewed"] = False
            repo.save_human_jd_decisions(
                session_id=session_id,
                jd_id=jd.jd_id,
                decisions=list(decisions_map.values()),
                bulk_tn_confirmed=False,
                blind_revealed=blind_revealed,
                is_complete=False,
            )
            st.session_state[sync_key] = {tp_key: None, fp_key: None, fn_key: None, tn_key: None}
            st.rerun()

    # ── Save, Reset, and Submit & Lock ─────────────────────────────────────────
    st.divider()
    act1, act2, act3 = st.columns(3)
    if act1.button("Save Current JD Progress", type="primary", disabled=is_locked, use_container_width=True):
        is_comp, acct, tot = _compute_jd_completeness(jd, canonical_skills, decisions_map)
        repo.save_human_jd_decisions(
            session_id=session_id,
            jd_id=jd.jd_id,
            decisions=list(decisions_map.values()),
            bulk_tn_confirmed=bool(jd_status.get("bulk_tn_confirmed", 0)),
            blind_revealed=blind_revealed,
            is_complete=is_comp,
        )
        if is_comp:
            st.success(f"Saved {jd.jd_id} ({acct}/{tot} skills classified — Complete!).")
        else:
            st.warning(f"Saved partial progress for {jd.jd_id} ({acct}/{tot} skills classified).")
        st.rerun()

    if act2.button("Reset Current JD", disabled=is_locked, use_container_width=True):
        for k in canonical_skills:
            decisions_map[k]["category"] = "UNCLASSIFIED"
            decisions_map[k]["importance"] = "NONE"
            decisions_map[k]["evidence"] = ""
            decisions_map[k]["notes"] = ""
            decisions_map[k]["reviewed"] = False
        repo.save_human_jd_decisions(
            session_id=session_id,
            jd_id=jd.jd_id,
            decisions=list(decisions_map.values()),
            bulk_tn_confirmed=False,
            blind_revealed=False,
            is_complete=False,
        )
        st.session_state[sync_key] = {tp_key: None, fp_key: None, fn_key: None, tn_key: None}
        st.rerun()

    all_jds_complete = completed_count == len(jds)
    if act3.button(
        "Submit and Lock Human Evaluation",
        disabled=is_locked or not all_jds_complete,
        use_container_width=True,
        help="Available once all JDs and all skills have been accounted for.",
    ):
        repo.lock_human_session(session_id)
        st.success("Human evaluation locked! Comparison & Failure Analysis pages are now unlocked.")
        st.rerun()

    if not is_locked and not all_jds_complete:
        st.caption(
            f"Final submission requires all {len(jds)} JDs to be 100% classified "
            f"(currently {completed_count}/{len(jds)} complete)."
        )
