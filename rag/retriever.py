"""Hybrid skill retriever: exact keyword, synonym match, FAISS semantic search, and full vocabulary fallback."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from pydantic import BaseModel, Field

from config.settings import get_settings
from rag.knowledge_base import SkillKnowledgeBase, SkillKnowledgeRecord


class RetrievalResult(BaseModel):
    exact_matches: List[str] = Field(default_factory=list)
    synonym_matches: Dict[str, str] = Field(default_factory=dict)  # alias -> canonical
    semantic_matches: List[Tuple[str, float]] = Field(default_factory=list)
    ambiguous_mentions: List[Dict[str, str]] = Field(default_factory=list)
    candidate_records: List[SkillKnowledgeRecord] = Field(default_factory=list)
    full_vocabulary: List[str] = Field(default_factory=list)
    retrieval_backend: str = "hybrid_faiss"


def _boundary_pattern(term: str) -> re.Pattern:
    escaped = re.escape(term)
    return re.compile(rf"(?<![A-Za-z0-9_+#]){escaped}(?![A-Za-z0-9_+#]|\.[A-Za-z0-9_])", re.IGNORECASE)


class HybridSkillRetriever:
    """Lightweight hybrid retriever with persistent FAISS index and full vocabulary fallback."""

    def __init__(
        self,
        kb: SkillKnowledgeBase,
        index_dir: Optional[str] = None,
        embedding_model_name: Optional[str] = None,
        use_embeddings: bool = True,
    ):
        settings = get_settings()
        self.kb = kb
        self.index_dir = Path(index_dir or settings.rag_index_dir) / kb.kb_hash
        self.embedding_model_name = embedding_model_name or settings.embedding_model
        self.use_embeddings = use_embeddings
        self._embedder = None
        self._faiss_index = None
        self._index_skills: List[str] = []
        self._backend_name = "lexical_hybrid"

        if self.use_embeddings:
            self._init_or_load_faiss()

    def _get_embedder(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer(self.embedding_model_name, device="cpu")
        return self._embedder

    def _init_or_load_faiss(self) -> None:
        try:
            import faiss

            index_file = self.index_dir / "skills.faiss"
            meta_file = self.index_dir / "skills_meta.json"
            if index_file.exists() and meta_file.exists():
                self._faiss_index = faiss.read_index(str(index_file))
                self._index_skills = json.loads(meta_file.read_text(encoding="utf-8"))
                if len(self._index_skills) == len(self.kb.records):
                    self._backend_name = "hybrid_faiss"
                    return

            # Build and persist FAISS index
            embedder = self._get_embedder()
            texts = [rec.to_document_text() for rec in self.kb.records]
            vectors = embedder.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
            vectors = np.asarray(vectors, dtype="float32")
            dim = vectors.shape[1]
            index = faiss.IndexFlatIP(dim)
            index.add(vectors)

            self.index_dir.mkdir(parents=True, exist_ok=True)
            faiss.write_index(index, str(index_file))
            self._index_skills = [rec.canonical_skill for rec in self.kb.records]
            meta_file.write_text(json.dumps(self._index_skills), encoding="utf-8")
            self._faiss_index = index
            self._backend_name = "hybrid_faiss"
        except Exception:
            # Graceful fallback to lexical + TF-IDF cosine when offline or model unavailable
            self._faiss_index = None
            self._backend_name = "lexical_tfidf_fallback"

    def _semantic_search(self, query_text: str, top_k: int = 15) -> List[Tuple[str, float]]:
        if self._faiss_index is not None:
            embedder = self._get_embedder()
            q_vec = embedder.encode([query_text], normalize_embeddings=True, convert_to_numpy=True)
            q_vec = np.asarray(q_vec, dtype="float32")
            k = min(top_k, len(self._index_skills))
            scores, indices = self._faiss_index.search(q_vec, k)
            out: List[Tuple[str, float]] = []
            for score, idx in zip(scores[0], indices[0]):
                if 0 <= idx < len(self._index_skills):
                    out.append((self._index_skills[idx], round(float(score), 4)))
            return out

        # Fallback: scikit-learn TF-IDF char+word similarity
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.metrics.pairwise import cosine_similarity

            docs = [rec.to_document_text() for rec in self.kb.records]
            vec = TfidfVectorizer(ngram_range=(1, 2), analyzer="word")
            mat = vec.fit_transform(docs + [query_text])
            sims = cosine_similarity(mat[-1], mat[:-1])[0]
            ranked = sorted(
                [(self.kb.records[i].canonical_skill, round(float(s), 4)) for i, s in enumerate(sims)],
                key=lambda x: x[1],
                reverse=True,
            )
            return ranked[:top_k]
        except Exception:
            return []

    def retrieve(self, description: str, top_k: int = 15) -> RetrievalResult:
        """Retrieve candidate skills via exact, synonym, semantic, and full-vocab fallback."""
        exact_matches: List[str] = []
        for skill in self.kb.canonical_skills:
            # Avoid matching single-letter 'R' inside lowercase text unless uppercase/standalone
            if skill == "R":
                if re.search(r"(?<![A-Za-z0-9_])R(?![A-Za-z0-9_])", description):
                    exact_matches.append(skill)
            elif _boundary_pattern(skill).search(description):
                exact_matches.append(skill)

        synonym_matches: Dict[str, str] = {}
        for alias, target in self.kb.synonym_config.get("canonical_synonyms", {}).items():
            if target in self.kb.record_map and _boundary_pattern(alias).search(description):
                synonym_matches[alias] = target

        ambiguous_mentions: List[Dict[str, str]] = []
        for alias, info in self.kb.synonym_config.get("ambiguous_aliases", {}).items():
            if _boundary_pattern(alias).search(description):
                ambiguous_mentions.append(
                    {
                        "mention": alias,
                        "candidate": info.get("candidate", ""),
                        "reason": info.get("reason", ""),
                    }
                )

        semantic_matches = self._semantic_search(description, top_k=top_k)

        candidate_set: Set[str] = set(exact_matches) | set(synonym_matches.values())
        for skill, _ in semantic_matches:
            candidate_set.add(skill)

        ordered_candidates = [
            self.kb.record_map[s] for s in self.kb.canonical_skills if s in candidate_set
        ]

        return RetrievalResult(
            exact_matches=exact_matches,
            synonym_matches=synonym_matches,
            semantic_matches=semantic_matches,
            ambiguous_mentions=ambiguous_mentions,
            candidate_records=ordered_candidates,
            full_vocabulary=list(self.kb.canonical_skills),
            retrieval_backend=self._backend_name,
        )
