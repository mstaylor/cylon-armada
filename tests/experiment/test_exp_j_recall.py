import os
import sys

import numpy as np
import pytest

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_SCRIPTS = os.path.join(_REPO, "target", "shared", "scripts")
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

from experiment import exp_j_recall as expj  # noqa: E402


class _BruteForceTable:
    def __init__(self, dim):
        self._rows = np.empty((0, dim), dtype=np.float32)

    def put(self, context_id, embedding):
        self._rows = np.vstack([self._rows, embedding[None, :]])

    def search(self, query, threshold, top_k):
        if self._rows.shape[0] == 0:
            return []
        sims = self._rows @ query
        order = np.argsort(-sims)[:top_k]
        return [{"index": int(i), "similarity": float(sims[i])} for i in order
                if sims[i] >= threshold]

    @property
    def size(self):
        return self._rows.shape[0]


def test_normalize_rows_gives_unit_rows_and_leaves_zero_rows_zero():
    out = expj.normalize_rows(np.array([[3.0, 4.0], [0.0, 0.0]]))
    np.testing.assert_allclose(out[0], [0.6, 0.8], rtol=1e-6)
    np.testing.assert_array_equal(out[1], [0.0, 0.0])
    assert out.dtype == np.float32


def test_recall_at_k_counts_set_overlap_per_query():
    exact = np.array([[0, 1, 2], [3, 4, 5]])
    retrieved = np.array([[2, 1, 0], [3, 9, 8]])
    assert expj.recall_at_k(retrieved, exact, 3) == pytest.approx((1.0 + 1.0 / 3) / 2)
    assert expj.recall_at_k(retrieved, exact, 1) == pytest.approx(0.5)


def test_recall_at_k_ignores_missing_slots_and_empty_input():
    assert expj.recall_at_k(np.array([[-1, -1]]), np.array([[0, 1]]), 2) == 0.0
    assert expj.recall_at_k(np.empty((0, 2)), np.empty((0, 2)), 2) == 0.0


def test_nearest_neighbor_cosine_recall_accepts_near_duplicate_neighbors():
    stored = expj.normalize_rows(np.array([[1.0, 0.0], [0.999, 0.04], [0.0, 1.0]]))
    exact = np.array([0, 0, 0])
    returned = np.array([0, 1, 2])
    assert expj.nearest_neighbor_cosine_recall(returned, exact, stored, 0.95) == pytest.approx(2 / 3)


def test_nearest_neighbor_cosine_recall_counts_no_result_as_miss():
    stored = expj.normalize_rows(np.eye(2))
    assert expj.nearest_neighbor_cosine_recall(np.array([-1]), np.array([0]), stored, 0.95) == 0.0


def test_sequential_hit_rate_on_empty_input_is_zero():
    assert expj.sequential_hit_rate(np.empty((0, 4), np.float32), 0.85, _BruteForceTable(4)) == 0.0


def test_sequential_hit_rate_stores_only_misses():
    vectors = expj.normalize_rows(np.array([[1, 0, 0], [1, 0.01, 0], [0, 1, 0], [0, 0, 1]]))
    table = _BruteForceTable(3)
    assert expj.sequential_hit_rate(vectors, 0.85, table) == pytest.approx(0.25)
    assert table.size == 3


def test_sequential_hit_rate_counts_exact_threshold_as_hit():
    vectors = expj.normalize_rows(np.array([[1.0, 0.0], [0.85, np.sqrt(1 - 0.85 ** 2)]]))
    threshold = float(vectors[0] @ vectors[1])
    assert expj.sequential_hit_rate(vectors, threshold, _BruteForceTable(2)) == pytest.approx(0.5)


def test_mean_and_sample_std_uses_n_minus_one():
    mean, std = expj.mean_and_sample_std([1.0, 2.0, 3.0, 4.0])
    assert mean == pytest.approx(2.5)
    assert std == pytest.approx(np.std([1, 2, 3, 4], ddof=1))
    assert expj.mean_and_sample_std([5.0]) == (5.0, 0.0)


def test_clustered_embeddings_hit_target_intra_cluster_cosine():
    rng = np.random.default_rng(7)
    dim, target = 512, 0.85
    sigma = expj.noise_scale_for_intra_cosine(dim, target)
    center = expj.normalize_rows(rng.standard_normal((1, dim)))
    points = expj.normalize_rows(center + rng.standard_normal((200, dim)) * sigma)
    pairwise = points @ points.T
    mean_off_diagonal = (pairwise.sum() - np.trace(pairwise)) / (200 * 199)
    assert mean_off_diagonal == pytest.approx(target, abs=0.02)
    out = expj.clustered_embeddings(50, dim, 10, target, rng)
    assert out.shape == (50, dim)
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1.0, rtol=1e-5)


def test_noise_scale_rejects_out_of_range_cosine():
    with pytest.raises(ValueError):
        expj.noise_scale_for_intra_cosine(256, 1.0)


def test_summarize_hit_rate_aggregates_across_orderings():
    rows = [{"source": "s", "dim": 4, "threshold": 0.85, "ordering": i, "hit_rate": h,
             "stored_after": n} for i, (h, n) in enumerate([(0.5, 2), (0.7, 4)])]
    summary = expj.summarize_hit_rate(rows)
    assert len(summary) == 1
    assert summary[0]["hit_rate"] == pytest.approx(0.6)
    assert summary[0]["hit_rate_std"] == pytest.approx(np.std([0.5, 0.7], ddof=1))
    assert summary[0]["orderings"] == 2


def test_context_table_searcher_matches_exact_search():
    context_table = pytest.importorskip("cylon_armada.context_table")
    rng = np.random.default_rng(3)
    stored = expj.normalize_rows(rng.standard_normal((64, 16)))
    searcher = expj.ContextTableSearcher(stored, context_table.ContextTable)
    query = stored[5]
    ids, sims = searcher.search(query, 3)
    expected = np.argsort(-(stored @ query))[:3]
    np.testing.assert_array_equal(ids, expected)
    assert sims[0] == pytest.approx(1.0, abs=1e-5)
