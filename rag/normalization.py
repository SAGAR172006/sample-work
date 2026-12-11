"""Dataset ingestion, validation, hashing, and deterministic skill normalization."""

from __future__ import annotations

import hashlib
import io
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from schemas.evaluation import (
    DatasetValidationResult,
    JobDescriptionRecord,
    NormalizedTag,
)

REQUIRED_JD_COLUMNS = ["jd_id", "title", "company", "description", "model_tags"]
REQUIRED_SKILL_COLUMNS = ["skill"]
DEFAULT_SYNONYMS_PATH = Path(__file__).resolve().parent.parent / "config" / "synonyms.json"


def load_synonym_config(path: Optional[Path] = None) -> Dict:
    """Load the frozen synonym and ambiguity configuration."""
    target = path or DEFAULT_SYNONYMS_PATH
    with open(target, "r", encoding="utf-8") as f:
        return json.load(f)


def _clean_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def decode_csv_bytes(raw_bytes: bytes) -> Tuple[str, str]:
    """Decode CSV bytes safely, trying utf-8-sig, utf-8, cp1252, latin-1."""
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return raw_bytes.decode(enc), enc
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="replace"), "utf-8-replace"


def compute_dataset_hash(jd_bytes: bytes, skill_bytes: bytes, policy_version: str = "1.0.0") -> str:
    """Compute a deterministic SHA-256 digest identifying the pair of datasets + policy."""
    hasher = hashlib.sha256()
    hasher.update(jd_bytes)
    hasher.update(b"::SKILL_SPLIT::")
    hasher.update(skill_bytes)
    hasher.update(f"::POLICY::{policy_version}".encode("utf-8"))
    return hasher.hexdigest()[:16]


class SkillNormalizer:
    """Deterministic normalizer mapping raw tags to canonical skills or preserving OOV."""

    def __init__(self, canonical_skills: List[str], synonym_config: Optional[Dict] = None):
        self.canonical_skills: List[str] = [_clean_whitespace(s) for s in canonical_skills]
        self.canonical_lookup: Dict[str, str] = {s.lower(): s for s in self.canonical_skills}
        self.config = synonym_config or load_synonym_config()
        raw_syns: Dict[str, str] = self.config.get("canonical_synonyms", {})
        self.synonyms: Dict[str, str] = {
            _clean_whitespace(k).lower(): _clean_whitespace(v)
            for k, v in raw_syns.items()
            if _clean_whitespace(v).lower() in self.canonical_lookup
        }
        self.ambiguous: Dict[str, Dict[str, str]] = {
            _clean_whitespace(k).lower(): v
            for k, v in self.config.get("ambiguous_aliases", {}).items()
        }

    def normalize_tag(self, raw_tag: str) -> NormalizedTag:
        cleaned = _clean_whitespace(raw_tag)
        lowered = cleaned.lower()

        # 1. Exact canonical match (case/whitespace normalized)
        if lowered in self.canonical_lookup:
            canonical = self.canonical_lookup[lowered]
            return NormalizedTag(
                raw_tag=cleaned,
                canonical_skill=canonical,
                is_canonical=True,
                is_oov=False,
                normalization_method="exact",
            )

        # 2. Unambiguous documented synonym / spelling variation
        if lowered in self.synonyms:
            canonical = self.canonical_lookup[self.synonyms[lowered].lower()]
            method = "spelling" if lowered.replace(" ", "") == canonical.lower().replace(" ", "") or "modeling" in lowered else "synonym"
            return NormalizedTag(
                raw_tag=cleaned,
                canonical_skill=canonical,
                is_canonical=True,
                is_oov=False,
                normalization_method=method,
            )

        # 3. Documented ambiguous alias (kept as distinct OOV FP per policy, flagged for review)
        if lowered in self.ambiguous:
            info = self.ambiguous[lowered]
            return NormalizedTag(
                raw_tag=cleaned,
                canonical_skill=None,
                is_canonical=False,
                is_oov=True,
                normalization_method="ambiguous_oov",
                ambiguous_candidate=info.get("candidate"),
                ambiguous_reason=info.get("reason"),
            )

        # 4. Out-of-vocabulary tag — preserved as distinct FP
        return NormalizedTag(
            raw_tag=cleaned,
            canonical_skill=None,
            is_canonical=False,
            is_oov=True,
            normalization_method="oov",
        )

    def normalize_tag_list(self, raw_tags: List[str]) -> Tuple[List[NormalizedTag], List[str], List[str], List[str], List[NormalizedTag]]:
        """Normalize a list of raw tags and deduplicate canonical/OOV keys per JD."""
        normalized: List[NormalizedTag] = []
        predicted_keys: List[str] = []
        seen_keys: set[str] = set()
        duplicates_removed: List[str] = []
        oov_tags: List[str] = []
        ambiguous_tags: List[NormalizedTag] = []

        for raw in raw_tags:
            nt = self.normalize_tag(raw)
            normalized.append(nt)
            key = nt.canonical_skill if nt.is_canonical and nt.canonical_skill else nt.raw_tag
            if key in seen_keys:
                duplicates_removed.append(nt.raw_tag)
                continue
            seen_keys.add(key)
            predicted_keys.append(key)
            if nt.is_oov:
                oov_tags.append(nt.raw_tag)
            if nt.normalization_method == "ambiguous_oov":
                ambiguous_tags.append(nt)

        return normalized, predicted_keys, duplicates_removed, oov_tags, ambiguous_tags


def parse_semicolon_tags(tag_cell: object) -> List[str]:
    """Split semicolon-separated model_tags cleanly, dropping empty segments."""
    if tag_cell is None or (isinstance(tag_cell, float) and pd.isna(tag_cell)):
        return []
    text = str(tag_cell).strip()
    if not text:
        return []
    return [_clean_whitespace(part) for part in text.split(";") if _clean_whitespace(part)]


def validate_and_load_datasets(
    jd_bytes: bytes,
    skill_bytes: bytes,
    policy_version: str = "1.0.0",
    synonym_config: Optional[Dict] = None,
) -> Tuple[DatasetValidationResult, List[JobDescriptionRecord], List[str]]:
    """Validate both uploaded CSVs and return normalized records + canonical skill list."""
    errors: List[str] = []
    warnings: List[str] = []

    jd_text, jd_enc = decode_csv_bytes(jd_bytes)
    skill_text, skill_enc = decode_csv_bytes(skill_bytes)

    try:
        jd_df = pd.read_csv(io.StringIO(jd_text), dtype=str, keep_default_na=False)
    except Exception as exc:
        errors.append(f"Failed to parse job descriptions CSV: {exc}")
        return DatasetValidationResult(is_valid=False, errors=errors), [], []

    try:
        skill_df = pd.read_csv(io.StringIO(skill_text), dtype=str, keep_default_na=False, skip_blank_lines=False)
    except Exception as exc:
        errors.append(f"Failed to parse skill list CSV: {exc}")
        return DatasetValidationResult(is_valid=False, errors=errors), [], []

    # Strip column header whitespace
    jd_df.columns = [c.strip() for c in jd_df.columns]
    skill_df.columns = [c.strip() for c in skill_df.columns]

    missing_jd_cols = [c for c in REQUIRED_JD_COLUMNS if c not in jd_df.columns]
    if missing_jd_cols:
        errors.append(f"Job descriptions CSV missing required columns: {missing_jd_cols}")

    missing_skill_cols = [c for c in REQUIRED_SKILL_COLUMNS if c not in skill_df.columns]
    if missing_skill_cols:
        errors.append(f"Skill list CSV missing required columns: {missing_skill_cols}")

    if errors:
        return DatasetValidationResult(
            is_valid=False,
            errors=errors,
            jd_encoding=jd_enc,
            skill_encoding=skill_enc,
        ), [], []

    # Validate canonical skill list
    raw_skills = [_clean_whitespace(s) for s in skill_df["skill"].tolist()]
    if any(not s for s in raw_skills):
        errors.append("Skill list CSV contains empty skill values.")
    seen_skills_lower: Dict[str, str] = {}
    canonical_skills: List[str] = []
    dup_skills: List[str] = []
    for s in raw_skills:
        if not s:
            continue
        low = s.lower()
        if low in seen_skills_lower:
            dup_skills.append(s)
        else:
            seen_skills_lower[low] = s
            canonical_skills.append(s)
    if dup_skills:
        errors.append(f"Skill list CSV contains duplicate skills: {dup_skills}")

    if not canonical_skills:
        errors.append("Skill list CSV contains no skills.")

    # Validate JDs
    if len(jd_df) == 0:
        errors.append("Job descriptions CSV contains 0 rows.")

    seen_jd_ids: set[str] = set()
    duplicate_jd_ids: List[str] = []
    for idx, row in jd_df.iterrows():
        jd_id = _clean_whitespace(row["jd_id"])
        if not jd_id:
            errors.append(f"Row {idx + 1} has an empty jd_id.")
        elif jd_id in seen_jd_ids:
            duplicate_jd_ids.append(jd_id)
        else:
            seen_jd_ids.add(jd_id)

        for req_col in ("title", "company", "description"):
            if not _clean_whitespace(row[req_col]):
                errors.append(f"JD {jd_id or f'row {idx + 1}'} has empty '{req_col}'.")

        raw_tag_str = row["model_tags"].strip()
        if not raw_tag_str:
            warnings.append(f"JD {jd_id or f'row {idx + 1}'} has empty model_tags.")
        elif "," in raw_tag_str and ";" not in raw_tag_str:
            warnings.append(
                f"JD {jd_id}: model_tags uses ',' without ';' — verify semicolon delimiter format."
            )

    if duplicate_jd_ids:
        errors.append(f"Duplicate jd_id values detected: {duplicate_jd_ids}")

    if errors:
        return DatasetValidationResult(
            is_valid=False,
            errors=errors,
            warnings=warnings,
            jd_count=len(jd_df),
            skill_count=len(canonical_skills),
            jd_encoding=jd_enc,
            skill_encoding=skill_enc,
        ), [], canonical_skills

    normalizer = SkillNormalizer(canonical_skills, synonym_config=synonym_config)
    records: List[JobDescriptionRecord] = []
    total_oov = 0
    total_dups = 0
    total_syn = 0
    total_ambiguous = 0

    for _, row in jd_df.iterrows():
        raw_tags = parse_semicolon_tags(row["model_tags"])
        norm_tags, pred_keys, dups, oov, ambig = normalizer.normalize_tag_list(raw_tags)
        total_oov += len(oov)
        total_dups += len(dups)
        total_ambiguous += len(ambig)
        total_syn += sum(1 for t in norm_tags if t.normalization_method in ("synonym", "spelling"))

        records.append(
            JobDescriptionRecord(
                jd_id=_clean_whitespace(row["jd_id"]),
                title=_clean_whitespace(row["title"]),
                company=_clean_whitespace(row["company"]),
                description=row["description"].strip(),
                raw_model_tags=raw_tags,
                normalized_tags=norm_tags,
                predicted_keys=pred_keys,
                duplicate_tags_removed=dups,
                oov_tags=oov,
                ambiguous_tags=ambig,
            )
        )

    if total_oov > 0:
        warnings.append(f"Detected {total_oov} out-of-vocabulary predicted tag occurrences (preserved as FP).")
    if total_ambiguous > 0:
        warnings.append(f"Detected {total_ambiguous} ambiguous predicted tag occurrences flagged for review.")
    if total_dups > 0:
        warnings.append(f"Deduplicated {total_dups} repeated canonical predictions across JDs.")

    dataset_hash = compute_dataset_hash(jd_bytes, skill_bytes, policy_version=policy_version)
    validation = DatasetValidationResult(
        is_valid=True,
        errors=errors,
        warnings=warnings,
        jd_count=len(records),
        skill_count=len(canonical_skills),
        dataset_hash=dataset_hash,
        jd_encoding=jd_enc,
        skill_encoding=skill_enc,
        oov_tag_count=total_oov,
        duplicate_tag_count=total_dups,
        synonym_normalized_count=total_syn,
        ambiguous_tag_count=total_ambiguous,
    )
    return validation, records, canonical_skills
