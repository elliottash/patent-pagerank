"""Fixture tests for the degree-degree helpers added to lib/graph.py for Figure A.9."""

from __future__ import annotations

import numpy as np
import pytest

from lib import graph


def tiny():
    """A five-node graph. Edges are (citing, cited).

    0 -> 2, 1 -> 2, 2 -> 3, 4 -> 2, 0 -> 3
    in-degree: node 2 has 3 citers, node 3 has 2, everything else 0.
    """
    src = np.array([0, 1, 2, 4, 0], dtype=np.int32)
    dst = np.array([2, 2, 3, 2, 3], dtype=np.int32)
    indeg = np.array([0, 0, 3, 2, 0], dtype=np.int64)
    return src, dst, indeg


def test_neighbour_degree_sums_matches_hand_computation():
    src, dst, indeg = tiny()
    sc, nc, sd, nd = graph.neighbour_degree_sums(src, dst, indeg)
    # node 2 is cited by 0, 1 and 4, all of in-degree 0
    assert nc[2] == 3 and sc[2] == 0.0
    # node 3 is cited by 2 (in-degree 3) and 0 (in-degree 0)
    assert nc[3] == 2 and sc[3] == 3.0
    # node 0 cites 2 and 3, in-degrees 3 and 2
    assert nd[0] == 2 and sd[0] == 5.0
    # node 2 cites only node 3
    assert nd[2] == 1 and sd[2] == 2.0
    assert nc.sum() == src.size and nd.sum() == src.size


def test_neighbour_degree_sums_chunking_is_exact():
    rng = np.random.default_rng(7)
    n = 40
    src = rng.integers(0, n, 500).astype(np.int32)
    dst = rng.integers(0, n, 500).astype(np.int32)
    indeg = np.bincount(dst, minlength=n).astype(np.int64)
    whole = graph.neighbour_degree_sums(src, dst, indeg, chunk=10_000)
    pieces = graph.neighbour_degree_sums(src, dst, indeg, chunk=7)
    for a, b in zip(whole, pieces):
        assert np.array_equal(a, b)


def test_configuration_model_baseline_formula():
    kin = np.array([0.0, 1.0, 3.0, 2.0])
    kout = np.array([2.0, 1.0, 1.0, 2.0])
    out = graph.configuration_model_baseline(kin, kout)
    m = kin.sum()
    assert out["n_edges"] == m
    assert out["panel_a"] == pytest.approx((kin * kout).sum() / m)
    assert out["panel_b"] == pytest.approx((kin * kin).sum() / m)


def test_configuration_model_baseline_rejects_empty_graph():
    with pytest.raises(ValueError):
        graph.configuration_model_baseline(np.zeros(3), np.ones(3))


def test_log_bin_centres_counts_and_min_count():
    focal = np.array([1, 1, 1, 1, 1, 100, 100, 100, 100, 100], dtype="float64")
    value = np.array([2.0] * 5 + [8.0] * 5)
    out = graph.log_bin(focal, value, n_bins=2, min_count=5)
    # The top bin's upper edge is exclusive, so the five 100s fall outside it.
    assert len(out) == 1
    assert out["n"].iloc[0] == 5
    assert out["mean"].iloc[0] == pytest.approx(2.0)
    assert out["x"].iloc[0] == pytest.approx(np.sqrt(1.0 * 10.0))
    # Raising min_count above the bin size drops the bin.
    assert graph.log_bin(focal, value, n_bins=2, min_count=6).empty


def test_log_bin_ignores_non_finite_rows():
    focal = np.array([1.0, 2.0, np.nan, 4.0, 8.0])
    value = np.array([1.0, np.inf, 3.0, 4.0, 5.0])
    out = graph.log_bin(focal, value, n_bins=1, min_count=1)
    # The inf value and the NaN focal drop out; the single bin is [1, 8), so the
    # focal-8 row sits on the exclusive upper edge and drops out too.
    assert out["n"].iloc[0] == 2
    assert out["mean"].iloc[0] == pytest.approx(2.5)
