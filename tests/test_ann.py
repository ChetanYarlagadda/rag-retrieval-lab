import faiss
import numpy as np
import pytest

from raglab import ann


def _unit_vectors(n: int, d: int, seed: int) -> np.ndarray:
    x = np.random.default_rng(seed).normal(size=(n, d)).astype("float32")
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_flat_index_returns_exact_inner_product_neighbours():
    xb, xq = _unit_vectors(500, 16, 0), _unit_vectors(20, 16, 1)
    scores, ids, lat = ann.time_queries(ann.build_index("Flat", xb), xq, 5)
    sims = xq @ xb.T
    expected = np.argsort(-sims, axis=1)[:, :5]
    np.testing.assert_array_equal(ids, expected)
    np.testing.assert_allclose(scores, np.take_along_axis(sims, expected, axis=1), rtol=1e-5)
    assert lat.shape == (20,) and (lat >= 0).all()


def test_neighbour_recall_ignores_order_and_counts_overlap():
    truth = np.array([[1, 2, 3, 4], [5, 6, 7, 8]])
    found = np.array([[4, 3, 2, 1], [5, 9, 10, -1]])  # all 4 recovered; 1 of 4 (-1 = empty slot)
    assert ann.neighbour_recall(found, truth) == pytest.approx((1.0 + 0.25) / 2)


def test_ivf_recall_rises_to_exact_when_every_list_is_probed():
    xb, xq = _unit_vectors(1000, 16, 2), _unit_vectors(30, 16, 3)
    _, truth, _ = ann.time_queries(ann.build_index("Flat", xb), xq, 10)
    index = ann.build_index("IVF-Flat", xb, nlist=16)
    recalls = []
    for nprobe in (1, 16):
        ann.set_search_param(index, "nprobe", nprobe)
        recalls.append(ann.neighbour_recall(ann.time_queries(index, xq, 10)[1], truth))
    assert recalls[0] < recalls[1] == pytest.approx(1.0)


def test_search_params_reach_the_wrapped_index():
    xb = _unit_vectors(1000, 32, 4)
    refine = ann.build_index("IVF-PQ + refine", xb, nlist=8, m=4, k_factor=4)
    ann.set_search_param(refine, "nprobe", 8)  # must land on the IVF-PQ base, not the refine wrapper
    assert faiss.downcast_index(refine.base_index).nprobe == 8 and refine.k_factor == 4
    hnsw = ann.build_index("HNSW", xb, M=16, efConstruction=40)
    ann.set_search_param(hnsw, "efSearch", 128)
    assert hnsw.hnsw.efSearch == 128
    ann.set_search_param(ann.build_index("Flat", xb), None, 0)  # parameter-free index: no-op


def test_index_size_tracks_vector_storage():
    xb = _unit_vectors(1000, 32, 5)
    flat_mb = ann.index_size_mb(ann.build_index("Flat", xb))
    assert flat_mb == pytest.approx(xb.nbytes / 2**20, rel=0.01)
    assert ann.index_size_mb(ann.build_index("SQ8", xb)) < 0.3 * flat_mb  # 1 byte vs 4 per dimension


def test_unknown_index_family_is_rejected():
    with pytest.raises(ValueError):
        ann.build_index("LSH", _unit_vectors(10, 8, 6))
