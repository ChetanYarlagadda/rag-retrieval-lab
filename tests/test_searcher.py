import numpy as np

from app.searcher import HybridSearcher, hybrid_candidates


def test_candidates_skip_documents_without_bm25_match():
    sparse = np.array([0.0, 0.0, 3.0, 0.0, 1.0, 0.0])
    dense = np.array([0.0, 0.1, 0.2, 0.8, 0.3, 0.9])
    # BM25 contributes only its two matches (2, 4), not zero-score fillers up to n.
    assert hybrid_candidates(sparse, dense, n=3).tolist() == [2, 3, 4, 5]


def test_candidates_fall_back_to_dense_when_no_term_matches():
    sparse = np.zeros(5)
    dense = np.array([0.1, 0.5, 0.4, 0.9, 0.2])
    assert hybrid_candidates(sparse, dense, n=2).tolist() == [1, 3]


class _FakeBM25:
    def __init__(self, scores: list[float]) -> None:
        self._scores = np.array(scores)

    def scores(self, query: str) -> np.ndarray:
        return self._scores


class _FakeEmbedder:
    def encode_queries(self, queries: list[str]) -> np.ndarray:
        return np.ones((len(queries), 1))


def _searcher(sparse: list[float], dense: list[float], candidates: int) -> HybridSearcher:
    """A HybridSearcher over fixed scores, skipping model loading in __init__."""
    s = HybridSearcher.__new__(HybridSearcher)
    s.doc_ids = ["A", "C", "B", "D"]
    s.titles = s.doc_ids
    s.texts = [""] * 4
    s.docs = s.doc_ids
    s.position = {d: i for i, d in enumerate(s.doc_ids)}
    s.alpha = 0.8
    s.candidates = candidates
    s.rerank_depth = 10
    s.bm25 = _FakeBM25(sparse)
    s.embedder = _FakeEmbedder()
    s.doc_emb = np.array(dense)[:, None]
    s.reranker = None
    return s


def test_unmatched_low_dense_document_does_not_change_ranking():
    # Only A shares a term with the query. C has no BM25 match and the lowest dense
    # score, so it is in neither top-2 list. Letting it in as a BM25 "candidate"
    # would stretch the dense min-max range and lift A (0.6) above D (0.55).
    # Fused scores over {A, B, D}: B 0.8, D 0.3, A 0.2; the list is cut to 2.
    s = _searcher(sparse=[1.0, 0.0, 0.0, 0.0], dense=[0.5, 0.1, 0.9, 0.65], candidates=2)
    hits = s.search("query", k=10, rerank=False)
    assert [h.doc_id for h in hits] == ["B", "D"]
