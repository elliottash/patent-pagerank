"""Fixture tests for lib/pagerank.py.

Small graphs with answers that can be written down or solved exactly. The two
things these tests protect are the pieces that are easy to get silently wrong in
a citation graph: the direction of the flow (rank must move from the citing
patent to the cited patent) and the treatment of dangling nodes, which are 16
percent of the V2 graph.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib import pagerank as pr  # noqa: E402

D = 0.85


def _solve(src, dst, n, **kw):
    return pr.pagerank(np.asarray(src, np.int32), np.asarray(dst, np.int32), n,
                       tol=1e-14, max_iter=2000, **kw)


# ------------------------------------------------------------- closed forms

def test_two_nodes_one_edge_closed_form():
    """Node 0 cites node 1; node 1 is dangling.

    r0 = (1-d)/2 + d*r1/2 and r0 + r1 = 1 give r0 = 0.5 / (1 + d) ... solved
    explicitly below: 1.425 r0 = 0.5, so r0 = 0.350877192982456.
    """
    res = _solve([0], [1], 2)
    assert res.n_dangling == 1
    assert res.scores[0] == pytest.approx(0.5 / 1.425, abs=1e-12)
    assert res.scores[1] == pytest.approx(1 - 0.5 / 1.425, abs=1e-12)
    assert res.scores.sum() == pytest.approx(1.0, abs=1e-12)


def test_symmetric_cycle_is_uniform():
    src = [0, 1, 2, 3]
    dst = [1, 2, 3, 0]
    res = _solve(src, dst, 4)
    assert res.n_dangling == 0
    assert np.allclose(res.scores, 0.25, atol=1e-12)


def test_isolated_graph_is_uniform():
    """No edges at all: every node is dangling and keeps the teleport share."""
    res = _solve([], [], 5)
    assert res.n_dangling == 5
    assert np.allclose(res.scores, 0.2, atol=1e-12)


@pytest.mark.parametrize("damping", [0.5, 0.85, 0.9])
def test_matches_dense_linear_solve(damping):
    rng = np.random.default_rng(20260918)
    n = 40
    src, dst = [], []
    for s in range(n):
        if s % 7 == 0:
            continue                      # leave some dangling nodes
        for t in rng.choice(n, size=3, replace=False):
            if t != s:
                src.append(s)
                dst.append(int(t))
    # de-duplicate, as the V2 edge list is de-duplicated
    pairs = sorted(set(zip(src, dst)))
    src = [p[0] for p in pairs]
    dst = [p[1] for p in pairs]
    res = _solve(src, dst, n, damping=damping)
    exact = pr.pagerank_dense_reference(src, dst, n, damping=damping)
    # The float32 link weights make the column sums differ from 1 in the last
    # float32 bit, so the iterate carries a mass drift of order 1e-7 that the
    # dense solve normalises away. The repository run has the same drift
    # (pagerank_summary.json reports total mass 1.0000000756). Compare shapes,
    # then check the drift separately.
    assert np.abs(res.scores / res.scores.sum() - exact).max() < 1e-13
    assert res.mass == pytest.approx(1.0, abs=1e-6)


# --------------------------------------------------------------- semantics

def test_rank_flows_from_citing_to_cited():
    """A highly cited patent must outrank its citers."""
    src = [1, 2, 3, 4]
    dst = [0, 0, 0, 0]
    res = _solve(src, dst, 5)
    assert res.scores[0] > res.scores[1:].max()
    assert list(res.indegree) == [4, 0, 0, 0, 0]
    assert list(res.outdegree) == [0, 1, 1, 1, 1]


def test_dangling_mass_is_redistributed_not_lost():
    """Without redistribution the vector would leak mass and not sum to 1."""
    src = [0, 0, 1]
    dst = [1, 2, 2]          # node 2 is dangling
    res = _solve(src, dst, 3)
    assert res.n_dangling == 1
    assert res.scores.sum() == pytest.approx(1.0, abs=1e-12)
    exact = pr.pagerank_dense_reference(src, dst, 3)
    assert np.abs(res.scores / res.scores.sum() - exact).max() < 1e-13


def test_every_score_is_at_least_the_teleport_floor():
    src = [0, 1]
    dst = [1, 2]
    res = _solve(src, dst, 6)
    n = 6
    floor = (1 - D) / n + D * res.scores[[3, 4, 5, 2]].sum() / n
    assert res.scores.min() >= floor - 1e-12
    # The three isolated nodes sit exactly on that floor and tie.
    assert res.scores[3] == pytest.approx(res.scores[4], abs=1e-15)
    assert res.scores[4] == pytest.approx(res.scores[5], abs=1e-15)


def test_csr_weights_are_float32_values_and_column_stochastic():
    src = [0, 0, 0, 1]
    dst = [1, 2, 3, 2]
    M, indeg, outdeg, dangling = pr.build_transition_csr(
        np.asarray(src, np.int32), np.asarray(dst, np.int32), 4)
    # Stored as float64, but every value is a float32 number: that is the
    # production engine's precision, widened once for the matvec.
    assert M.dtype == np.float64
    assert np.array_equal(M.data, M.data.astype(np.float32).astype(np.float64))
    col_sums = np.asarray(M.sum(axis=0)).ravel()
    assert col_sums[0] == pytest.approx(1.0, abs=1e-6)
    assert col_sums[1] == pytest.approx(1.0, abs=1e-6)
    assert col_sums[2] == 0.0 and col_sums[3] == 0.0   # dangling columns
    assert list(dangling) == [2, 3]
    assert list(outdeg) == [3, 1, 0, 0]
    assert list(indeg) == [0, 1, 2, 1]


# ------------------------------------------------------------- convergence

def test_tolerance_and_iteration_reporting():
    src = [0, 1, 2]
    dst = [1, 2, 0]
    res = pr.pagerank(np.asarray(src, np.int32), np.asarray(dst, np.int32), 3,
                      tol=1e-6, max_iter=200)
    assert res.converged
    assert res.final_delta < 1e-6
    assert res.iterations == len(res.delta_history)
    assert res.summary()["n_nodes"] == 3


def test_max_iter_is_respected_without_convergence():
    src = [0, 1, 2]
    dst = [1, 2, 0]
    # tol = 0 can never be met, so the run must stop on max_iter.
    res = pr.pagerank(np.asarray(src, np.int32), np.asarray(dst, np.int32), 3,
                      tol=0.0, max_iter=3)
    assert res.iterations == 3
    assert not res.converged


def test_lower_damping_pulls_scores_towards_uniform():
    src = [1, 2, 3]
    dst = [0, 0, 0]
    high = _solve(src, dst, 4, damping=0.85)
    low = _solve(src, dst, 4, damping=0.50)
    assert high.scores[0] > low.scores[0] > 0.25


# ------------------------------------------- streaming builder (pipeline path)

def test_streaming_csr_matches_in_memory_build(tmp_path):
    """The streamed build of pipeline/02_pagerank.py must be identical.

    The pipeline writes edges.parquet in (dst_idx, src_idx) order and then
    streams it straight into the CSR. That has to give bit-identical values to
    building the same matrix in memory from the unsorted edge list.
    """
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")

    rng = np.random.default_rng(20260918)
    n = 60
    pairs = sorted({(int(a), int(b)) for a, b in
                    zip(rng.integers(0, n, 400), rng.integers(0, n, 400))
                    if a != b and a % 11})
    src = np.asarray([p[0] for p in pairs], np.int32)
    dst = np.asarray([p[1] for p in pairs], np.int32)

    order = np.lexsort((src, dst))
    path = tmp_path / "edges.parquet"
    pq.write_table(pa.table({"src_idx": pa.array(src[order], pa.int32()),
                             "dst_idx": pa.array(dst[order], pa.int32())}), path)

    M1, ind1, out1, dang1 = pr.build_transition_csr(src, dst, n)
    M2, ind2, out2, dang2 = pr.build_transition_csr_streaming(path, n)
    assert np.array_equal(M1.indptr, M2.indptr)
    assert np.array_equal(M1.indices, M2.indices)
    assert np.array_equal(M1.data, M2.data)
    assert np.array_equal(ind1, ind2) and np.array_equal(out1, out2)
    assert np.array_equal(dang1, dang2)

    r1 = pr.pagerank_from_csr(M1, ind1, out1, dang1, tol=1e-14, max_iter=2000)
    r2 = pr.pagerank_from_csr(M2, ind2, out2, dang2, tol=1e-14, max_iter=2000)
    assert np.array_equal(r1.scores, r2.scores)


def test_streaming_csr_rejects_unordered_edges(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    path = tmp_path / "bad.parquet"
    pq.write_table(pa.table({"src_idx": pa.array([0, 1, 2], pa.int32()),
                             "dst_idx": pa.array([2, 0, 1], pa.int32())}), path)
    with pytest.raises(AssertionError, match="ordered by dst_idx"):
        pr.build_transition_csr_streaming(path, 3)
