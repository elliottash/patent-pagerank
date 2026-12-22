#!/usr/bin/env python3
"""Fixture tests for lib/age_adjust.py: cohorts, cells, windows and the guard."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from lib import age_adjust as aa  # noqa: E402


def three_cohorts() -> pd.DataFrame:
    """Three filing-year cohorts: 4 rows, 4 rows, and 2 rows (below MIN_COHORT)."""
    return pd.DataFrame({
        "publication_number": ["US-1-A", "US-2-A", "US-3-A", "US-4-A",
                               "US-5-A", "US-6-A", "US-7-A", "US-8-A",
                               "US-9-A", "US-10-A", "US-11-A"],
        "pagerank": [1.0, 2.0, 3.0, 4.0,
                     10.0, 20.0, 20.0, 30.0,
                     5.0, 7.0, 9.0],
        "filing_year": [2000, 2000, 2000, 2000,
                        2001, 2001, 2001, 2001,
                        2002, 2002, None],
        "cpc_section": ["G", "G", "A", "A",
                        "G", "G", "G", "Z",
                        "A", "A", "G"],
        "indegree": [0, 1, 2, 3, 0, 1, 1, 2, 0, 1, 0],
        "grant_date": [20000101] * 11,
    })


# --------------------------------------------------------------- cohort block

def test_cohort_mean_rescaling_on_three_cohorts():
    out = aa.cohort_rescale(three_cohorts(), min_cohort=4)
    # Cohort 2000 mean = 2.5, cohort 2001 mean = 20.0.
    assert out["pr_rescaled_mean"].iloc[:4].to_numpy() == pytest.approx(
        np.array([1, 2, 3, 4]) / 2.5)
    assert out["pr_rescaled_mean"].iloc[4:8].to_numpy() == pytest.approx(
        np.array([10, 20, 20, 30]) / 20.0)
    # Cohort 2002 has 2 members, below min_cohort, and row 11 has no year.
    assert out["pr_rescaled_mean"].iloc[8:].isna().all()


def test_log_z_score_matches_the_definition():
    out = aa.cohort_rescale(three_cohorts(), min_cohort=4)
    lp = np.log(np.array([1.0, 2.0, 3.0, 4.0]))
    want = (lp - lp.mean()) / lp.std(ddof=1)
    assert out["pr_lz_score"].iloc[:4].to_numpy() == pytest.approx(want)
    assert out["pr_lz_score"].iloc[:4].mean() == pytest.approx(0.0, abs=1e-12)


def test_cohort_percentile_averages_ties_and_matches_pandas():
    out = aa.cohort_rescale(three_cohorts(), min_cohort=4)
    # Cohort 2001: 10, 20, 20, 30 -> ranks 1, 2.5, 2.5, 4 over 4 members.
    assert out["pr_cohort_pct"].iloc[4:8].to_numpy() == pytest.approx(
        np.array([1, 2.5, 2.5, 4]) / 4 * 100)
    df = three_cohorts()
    want = (df[df["filing_year"] == 2000]
            .groupby("filing_year")["pagerank"].rank(pct=True) * 100)
    assert out["pr_cohort_pct"].iloc[:4].to_numpy() == pytest.approx(want.to_numpy())


def test_grouped_percentile_equals_pandas_on_random_data():
    rng = np.random.default_rng(20260918)
    v = rng.integers(0, 5, size=500).astype("float64")     # heavy ties
    g = rng.integers(0, 4, size=500).astype("int64")
    valid = rng.random(500) > 0.1
    got = aa.grouped_percentile(v, g, valid)
    df = pd.DataFrame({"v": v[valid], "g": g[valid]})
    want = df.groupby("g")["v"].rank(pct=True).to_numpy() * 100
    assert got[valid] == pytest.approx(want)
    assert np.isnan(got[~valid]).all()


def test_cell_rescaling_uses_year_by_section_cells_and_only_sections_A_to_H():
    out = aa.cell_rescale(three_cohorts(), min_cell=2)
    # 2000 x G: mean of 1 and 2 = 1.5; 2000 x A: mean of 3 and 4 = 3.5.
    assert out["pr_rescaled_mean_tech"].iloc[:2].to_numpy() == pytest.approx(
        np.array([1.0, 2.0]) / 1.5)
    assert out["pr_rescaled_mean_tech"].iloc[2:4].to_numpy() == pytest.approx(
        np.array([3.0, 4.0]) / 3.5)
    # Section Z is outside A-H, so that row gets NaN.
    assert np.isnan(out["pr_rescaled_mean_tech"].iloc[7])
    # Row 11 has no filing year.
    assert np.isnan(out["pr_rescaled_mean_tech"].iloc[10])


# -------------------------------------------------------------- Mariani block

def mariani_fixture(n: int = 40, degenerate_from: int = 30) -> pd.DataFrame:
    """A grant-ordered fixture whose newest block has a degenerate window.

    The first ``degenerate_from`` grants have spread-out PageRank and at least
    one forward citation each. The rest sit at a common floor with no
    citations, which is the 2026 pattern that breaks the unguarded z-score.
    """
    pr = np.concatenate([np.linspace(1.0, 30.0, degenerate_from),
                         np.full(n - degenerate_from, 0.5)])
    ind = np.concatenate([np.arange(1, degenerate_from + 1),
                          np.zeros(n - degenerate_from, dtype=int)])
    pr[n - 1] = 0.5001                      # one newest grant barely above the floor
    ind[n - 1] = 1
    return pd.DataFrame({
        "publication_number": [f"US-{i + 1}-A" for i in range(n)],
        "pagerank": pr,
        "indegree": ind.astype("int64"),
        "grant_date": 19000101 + np.arange(n),
    })


def test_window_bounds_are_index_clamped():
    lo, hi = aa.window_bounds(40, delta=10)
    assert lo[0] == 0 and hi[0] == 10
    assert lo[39] == 30 and hi[39] == 40
    assert (hi - lo == 10).all()
    assert (lo[1:] >= lo[:-1]).all()


def test_window_mean_sd_matches_a_direct_computation():
    rng = np.random.default_rng(20260918)
    x = rng.random(200) * 1e-8
    lo, hi = aa.window_bounds(200, delta=20)
    mean, sd = aa.window_mean_sd(x, lo, hi, 20)
    for i in (0, 57, 199):
        w = x[lo[i]:hi[i]]
        assert mean[i] == pytest.approx(w.mean(), rel=1e-12)
        assert sd[i] == pytest.approx(w.std(ddof=1), rel=1e-9)


def test_guard_flags_the_degenerate_window_and_the_unguarded_score_does_not():
    df = mariani_fixture()
    out = aa.mariani_rescale(df, delta=10, n_min_cited=5, cv_min=0.10)
    # The last row is one citation above a flat floor: unguarded it is a huge
    # outlier, guarded it is NaN.
    assert out["R_p_unguarded"].iloc[-1] > 2.0
    assert np.isnan(out["R_p"].iloc[-1])
    assert not bool(out["R_p_estimable"].iloc[-1])
    # Old, well-populated windows stay estimable.
    assert bool(out["R_p_estimable"].iloc[0])
    assert out["R_p"].iloc[0] == pytest.approx(out["R_p_unguarded"].iloc[0])
    # Every row the guard rejects carries NaN, so a descending sort is safe.
    rejected = ~out["R_p_estimable"].to_numpy()
    assert np.isnan(out["R_p"].to_numpy()[rejected]).all()


def test_guard_off_reproduces_the_unguarded_score():
    df = mariani_fixture()
    out = aa.mariani_rescale(df, delta=10, n_min_cited=5, cv_min=0.10, guard=False)
    finite = out["R_p"].notna().to_numpy()
    assert out["R_p"].to_numpy()[finite] == pytest.approx(
        out["R_p_unguarded"].to_numpy()[finite])


def test_fully_degenerate_window_gives_nan_even_without_the_guard():
    """sd = 0 is the only guard scripts/23 has; it still applies."""
    df = pd.DataFrame({
        "publication_number": [f"US-{i}-A" for i in range(10)],
        "pagerank": np.full(10, 3.0),
        "indegree": np.zeros(10, dtype="int64"),
        "grant_date": 19000101 + np.arange(10),
    })
    out = aa.mariani_rescale(df, delta=10, n_min_cited=0, cv_min=0.0, guard=False)
    assert out["R_p"].isna().all()
    assert not out["R_p_estimable"].any()


def test_universe_predicate_and_ordering():
    df = pd.DataFrame({
        "publication_number": ["US-300-A", "US-100-A", "US-D5-S", "US-PP7-P2",
                               "US-RE9-E", "US-H1-H", "US-T2-I4",
                               "US-2020123456-A1", "US-400-A", "US-AI120-I3"],
        "pagerank": np.arange(10, dtype="float64") + 1,
        "indegree": np.arange(10, dtype="int64"),
        "grant_date": [19000102, 19000101, 19000103, 19000104, 19000105,
                       19000106, 19000107, 19000108, 0, 19000109],
    })
    uni = aa.mariani_universe(df)
    # Applications, design, plant, reissue, SIR and defensive rows are out;
    # a zero grant date is out; the AI series is kept, as scripts/23 keeps it.
    assert list(uni["publication_number"]) == ["US-100-A", "US-300-A", "US-AI120-I3"]
    # The caller's index survives, so results can be written back by label.
    assert list(uni.index) == [1, 0, 9]


def test_add_mariani_leaves_rows_outside_the_universe_unestimable():
    df = pd.DataFrame({
        "publication_number": ["US-1-A", "US-D2-S", "US-3-A"],
        "pagerank": [1.0, 2.0, 3.0],
        "indegree": [1, 1, 1],
        "grant_date": [19000101, 19000102, 19000103],
    })
    out = aa.add_mariani(df, delta=2, n_min_cited=0, cv_min=0.0)
    design = out.loc[out["publication_number"] == "US-D2-S"]
    assert np.isnan(design["R_p"].iat[0])
    assert not bool(design["R_p_estimable"].iat[0])
    assert not bool(design["in_mariani_universe"].iat[0])
