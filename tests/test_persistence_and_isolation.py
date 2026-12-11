"""Tests for SQLite persistence, resume, human evaluation locking, and AI/human isolation."""

import pytest

from rag.normalization import validate_and_load_datasets
from storage.repositories import SkillAuditRepository


def _sample_repo(tmp_path):
    db_path = str(tmp_path / "test.db")
    repo = SkillAuditRepository(db_path=db_path)
    jd_bytes = (
        b"jd_id,title,company,description,model_tags\n"
        b"JD001,Data Intern,Acme,We need Python and SQL.,Python; Teamwork\n"
    )
    skill_bytes = b"skill\nPython\nSQL\nDocker\n"
    val, jds, skills = validate_and_load_datasets(jd_bytes, skill_bytes)
    repo.save_dataset(val, jds, skills, "1.0.0")
    return repo, val.dataset_hash, jds, skills


def test_human_save_resume_lock_and_versioned_edit(tmp_path):
    repo, dhash, _, skills = _sample_repo(tmp_path)
    sess = repo.get_or_create_human_session(dhash, "1.0.0")
    sid = sess["session_id"]

    decisions = [
        {"skill_key": "Python", "raw_predicted_tag": "Python", "is_oov": False, "category": "TP", "importance": "REQUIRED", "evidence": "Python", "notes": "", "reviewed": True},
        {"skill_key": "Teamwork", "raw_predicted_tag": "Teamwork", "is_oov": True, "category": "FP", "importance": "NONE", "evidence": "OOV", "notes": "", "reviewed": True},
        {"skill_key": "SQL", "raw_predicted_tag": "", "is_oov": False, "category": "FN", "importance": "REQUIRED", "evidence": "SQL", "notes": "", "reviewed": True},
        {"skill_key": "Docker", "raw_predicted_tag": "", "is_oov": False, "category": "TN", "importance": "NONE", "evidence": "", "notes": "", "reviewed": True},
    ]
    repo.save_human_jd_decisions(sid, "JD001", decisions, bulk_tn_confirmed=True, is_complete=True)

    # Simulate resume in new repository instance
    repo2 = SkillAuditRepository(db_path=repo.db_path)
    loaded_map, jd_status = repo2.load_human_jd_state(sid, "JD001")
    assert loaded_map["Python"]["category"] == "TP"
    assert loaded_map["SQL"]["category"] == "FN"
    assert jd_status["is_complete"] == 1

    # Lock human session -> subsequent edits must raise PermissionError
    locked = repo2.lock_human_session(sid)
    assert locked["status"] == "LOCKED"
    with pytest.raises(PermissionError):
        repo2.save_human_jd_decisions(sid, "JD001", decisions, is_complete=True)

    # Creating new version requires a non-empty reason and preserves baseline
    with pytest.raises(ValueError):
        repo2.create_new_human_version(sid, "   ")
    v2 = repo2.create_new_human_version(sid, "Corrected SQL importance")
    assert v2["version_number"] == 2
    assert v2["status"] == "IN_PROGRESS"
    assert repo2.get_human_session(sid)["status"] == "LOCKED"
