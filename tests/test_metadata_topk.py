"""Fixture tests for metadata.top_k_first_mask, added for Figure A.10."""

from __future__ import annotations

import numpy as np
import pandas as pd

from lib import metadata


def _pandas_reference(values, k):
    return (pd.Series(values).rank(ascending=False, method="first") <= k).to_numpy()


def test_matches_pandas_rank_on_random_data_with_ties():
    rng = np.random.default_rng(11)
    v = rng.integers(0, 12, 400).astype("float64")
    v[rng.integers(0, 400, 40)] = np.nan
    for k in (0, 1, 7, 50, 399, 400, 500):
        assert np.array_equal(metadata.top_k_first_mask(v, k),
                              _pandas_reference(v, k)), k


def test_ties_are_broken_by_row_order():
    v = np.array([5.0, 5.0, 5.0, 1.0])
    m = metadata.top_k_first_mask(v, 2)
    assert m.tolist() == [True, True, False, False]


def test_missing_values_never_qualify():
    v = np.array([np.nan, np.nan, 1.0])
    assert metadata.top_k_first_mask(v, 3).tolist() == [False, False, True]
    assert metadata.top_k_first_mask(np.full(4, np.nan), 2).sum() == 0
