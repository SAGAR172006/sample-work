"""Tests for CSV validation, normalization, synonyms, ambiguity, OOV, and deduplication."""

from pathlib import Path

from rag.normalization import (
    SkillNormalizer,
    parse_semicolon_tags,
    validate_and_load_datasets,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def test_real_bundled_datasets_validate_cleanly():
    jd_bytes = (DATA_DIR / "job-descriptions-tagged.csv").read_bytes()
    skill_bytes = (DATA_DIR / "skill-list.csv").read_bytes()

    val, jds, skills = validate_and_load_datasets(jd_bytes, skill_bytes)
    assert val.is_valid is True
    assert val.jd_count == 50
    assert val.skill_count == 54
    assert val.errors == []
    assert val.oov_tag_count > 0
    assert val.synonym_normalized_count > 0
    assert len(jds) == 50
    assert len(skills) == 54


def test_csv_validation_catches_errors():
    bad_jd = b"jd_id,title,company,description,model_tags\nJD001,Dev,Acme,,Python\nJD001,Dev2,Acme,Desc,SQL\n"
    bad_skill = b"skill\nPython\nPython\n\n"

    val, jds, _ = validate_and_load_datasets(bad_jd, bad_skill)
    assert val.is_valid is False
    assert any("empty 'description'" in e for e in val.errors)
    assert any("Duplicate jd_id" in e for e in val.errors)
    assert any("empty skill" in e for e in val.errors)
    assert any("duplicate skills" in e.lower() for e in val.errors)
    assert jds == []


def test_csv_missing_columns_and_cp1252_encoding():
    jd_bytes = "jd_id,title,company,description,model_tags\nJD1,Analyst,Acme,Analyze data — Excel,Excel\n".encode("cp1252")
    skill_bytes = b"skill\nMicrosoft Excel\n"
    val, jds, _ = validate_and_load_datasets(jd_bytes, skill_bytes)
    assert val.is_valid is True
    assert jds[0].predicted_keys == ["Microsoft Excel"]

    missing_col_jd = b"jd_id,title\nJD1,Analyst\n"
    val2, _, _ = validate_and_load_datasets(missing_col_jd, skill_bytes)
    assert val2.is_valid is False
    assert any("missing required columns" in e for e in val2.errors)


def test_synonym_capitalization_whitespace_and_duplicates():
    canon = ["Java", "JavaScript", "Node.js", "Machine Learning", "Financial Modelling", "Microsoft Excel", "PostgreSQL", "REST APIs"]
    norm = SkillNormalizer(canon)

    assert norm.normalize_tag("  js  ").canonical_skill == "JavaScript"
    assert norm.normalize_tag("Node").canonical_skill == "Node.js"
    assert norm.normalize_tag("ML").canonical_skill == "Machine Learning"
    assert norm.normalize_tag("Financial Modeling").canonical_skill == "Financial Modelling"
    assert norm.normalize_tag("excel").canonical_skill == "Microsoft Excel"
    assert norm.normalize_tag("Postgres").canonical_skill == "PostgreSQL"

    # Java vs JavaScript must NOT conflate
    assert norm.normalize_tag("Java").canonical_skill == "Java"
    assert norm.normalize_tag("JavaScript").canonical_skill == "JavaScript"

    # Ambiguous alias API must NOT auto-map to REST APIs
    api_tag = norm.normalize_tag("API")
    assert api_tag.is_canonical is False
    assert api_tag.is_oov is True
    assert api_tag.normalization_method == "ambiguous_oov"
    assert api_tag.ambiguous_candidate == "REST APIs"

    # Duplicate canonical predictions counted once
    raw = parse_semicolon_tags("Python;  JS ; JavaScript ; Leadership ; leadership")
    norm2 = SkillNormalizer(["Python", "JavaScript"])
    _, pred_keys, dups, oov, _ = norm2.normalize_tag_list(raw)
    assert pred_keys == ["Python", "JavaScript", "Leadership", "leadership"]
    assert dups == ["JavaScript"]
    assert "Leadership" in oov
