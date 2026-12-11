"""Tests for Human Evaluation UI restrictions/completeness helpers and Hybrid RAG retriever."""

from rag.knowledge_base import SkillKnowledgeBase
from rag.normalization import validate_and_load_datasets
from rag.retriever import HybridSkillRetriever
from ui.human_evaluation import _compute_jd_completeness, _get_predicted_key_maps


def test_human_ui_category_restrictions_and_completeness():
    jd_bytes = (
        b"jd_id,title,company,description,model_tags\n"
        b"JD003,Backend Intern,Vayu,Must know Docker and Node.js.,Node; Leadership; Docker\n"
    )
    skill_bytes = b"skill\nDocker\nNode.js\nPython\nSQL\n"
    val, jds, skills = validate_and_load_datasets(jd_bytes, skill_bytes)
    assert val.is_valid
    jd = jds[0]

    valid_preds, oov_preds, meta = _get_predicted_key_maps(jd)
    assert valid_preds == ["Node.js", "Docker"]
    assert oov_preds == ["Leadership"]
    assert meta["Node.js"]["raw_tag"] == "Node"

    # Unclassified canonical skills -> incomplete!
    partial_map = {
        "Leadership": {"category": "FP"},
        "Node.js": {"category": "TP"},
        "Docker": {"category": "TP"},
        "Python": {"category": "UNCLASSIFIED"},
        "SQL": {"category": "UNCLASSIFIED"},
    }
    complete, acct, total = _compute_jd_completeness(jd, skills, partial_map)
    assert complete is False
    assert acct == 3
    assert total == 5

    # All canonical + OOV accounted for -> complete!
    full_map = dict(partial_map)
    full_map["Python"] = {"category": "TN"}
    full_map["SQL"] = {"category": "TN"}
    complete2, acct2, total2 = _compute_jd_completeness(jd, skills, full_map)
    assert complete2 is True
    assert acct2 == 5
    assert total2 == 5


def test_hybrid_retriever_handles_java_vs_javascript_and_r():
    skills = ["Java", "JavaScript", "R", "Research", "REST APIs", "Node.js", "Python"]
    kb = SkillKnowledgeBase(skills)
    ret = HybridSkillRetriever(kb, use_embeddings=False)

    res = ret.retrieve("We use Research, REST APIs, Node, and JavaScript every day.")
    assert "JavaScript" in res.exact_matches
    assert "Java" not in res.exact_matches
    assert "Research" in res.exact_matches
    assert "R" not in res.exact_matches
    assert res.synonym_matches.get("node") == "Node.js"
    assert res.full_vocabulary == skills


def test_streamlit_app_renders_cleanly(tmp_path, monkeypatch):
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("SQLITE_DB_PATH", str(tmp_path / "app_smoke.db"))
    app_path = str(Path(__file__).resolve().parent.parent / "app.py")
    at = AppTest.from_file(app_path, default_timeout=20)
    at.run()
    assert not at.exception
    assert len(at.header) >= 1
    assert "Setup & AI Evaluation" in at.header[0].value

    # Click "Load Bundled Datasets (data/)"
    load_btns = [b for b in at.button if "Load Bundled Datasets" in b.label]
    assert len(load_btns) == 1
    load_btns[0].click().run()
    assert not at.exception

    # Switch to Page 2 (Human Evaluation)
    at.sidebar.radio[0].set_value("2. Human Evaluation").run()
    assert not at.exception
    assert any("Human Evaluation" in h.value for h in at.header)

