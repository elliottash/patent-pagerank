#!/usr/bin/env python3
"""Fixture tests for lib/metadata.py: the join, the percentiles, the reader."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from lib import metadata as md  # noqa: E402


def make_scores() -> pd.DataFrame:
    return pd.DataFrame({
        "publication_number": pd.array(
            ["US-100-A", "US-200-A", "US-300-B2", "US-D400-S", "US-500-A"],
            dtype="string"),
        "pagerank": [4.0, 1.0, 2.0, 2.0, 3.0],
        "outdegree": np.array([1, 0, 2, 0, 3], dtype="int32"),
        "indegree": np.array([7, 0, 3, 3, 1], dtype="int32"),
    })


def make_meta() -> pd.DataFrame:
    return pd.DataFrame({
        "publication_number": pd.array(
            ["US-100-A", "US-200-A", "US-300-B2", "US-D400-S", "US-999-A"],
            dtype="string"),
        "filing_year": pd.array([1990, 1991, 1992, 1993, 1994], dtype="Int64"),
        "grant_year": pd.array([1992, 1993, 1994, 1995, 1996], dtype="Int64"),
        "grant_date": pd.array([19920101, 19930101, 19940101, 19950101, 19960101],
                               dtype="Int64"),
        "cpc_code": pd.array(["G06F1/00", "A01B2/00", "H01L3/00", "D0601/00",
                              "G06F9/00"], dtype="string"),
        "cpc_section": pd.array(["G", "A", "H", "D", "G"], dtype="string"),
        "cpc_group": pd.array(["G06F", "A01B", "H01L", "D060", "G06F"],
                              dtype="string"),
    })


# ------------------------------------------------------------------ percentiles

def test_average_rank_matches_pandas_with_ties():
    x = np.array([4.0, 1.0, 2.0, 2.0, 3.0, 2.0])
    got = md.average_rank(x)
    want = pd.Series(x).rank(method="average").to_numpy()
    assert np.allclose(got, want, rtol=0, atol=0)


def test_percentiles_are_average_ranks_over_all_rows():
    df = md.add_percentiles(make_scores().copy())
    n = len(df)
    # pagerank 1,2,2,3,4 -> average ranks 5,1,2.5,2.5,4
    assert np.allclose(df["pr_pct"].to_numpy(),
                       np.array([5, 1, 2.5, 2.5, 4]) / n * 100)
    # indegree 7,0,3,3,1 -> average ranks 5,1,3.5,3.5,2
    assert np.allclose(df["cit_pct"].to_numpy(),
                       np.array([5, 1, 3.5, 3.5, 2]) / n * 100)
    assert np.allclose(df["pct_div"].to_numpy(),
                       df["pr_pct"].to_numpy() - df["cit_pct"].to_numpy())


def test_percentile_universe_includes_non_utility_documents():
    """Script 03 ranks over ALL nodes, design documents included."""
    df = md.add_percentiles(make_scores().copy())
    design = df.loc[df["publication_number"] == "US-D400-S", "pr_pct"].iat[0]
    assert design == pytest.approx(2.5 / 5 * 100)


# ------------------------------------------------------------------- the join

def test_attach_metadata_keeps_row_order_and_count():
    scores, meta = make_scores(), make_meta()
    out = md.attach_metadata(scores, meta)
    assert len(out) == len(scores)
    assert list(out["publication_number"]) == list(scores["publication_number"])
    # US-500-A has no metadata row; US-999-A is metadata with no node.
    assert pd.isna(out.loc[out["publication_number"] == "US-500-A",
                           "filing_year"].iat[0])
    assert "US-999-A" not in list(out["publication_number"])


def test_load_meta_derives_section_and_group(tmp_path):
    meta = make_meta().drop(columns=["cpc_section", "cpc_group"])
    p = tmp_path / "patent_meta.parquet"
    pq.write_table(pa.Table.from_pandas(meta, preserve_index=False), p)
    got = md.load_meta(p)
    assert list(got["cpc_section"]) == ["G", "A", "H", "D", "G"]
    assert list(got["cpc_group"]) == ["G06F", "A01B", "H01L", "D060", "G06F"]


def test_add_series_columns_uses_names_when_no_nodes_file(monkeypatch, tmp_path):
    monkeypatch.setattr(md, "config", _cfg(tmp_path))
    out = md.add_series_columns(make_scores())
    assert list(out["series"]) == ["utility", "utility", "utility",
                                   "design", "utility"]
    assert list(out["is_utility"]) == [True, True, True, False, True]


# ------------------------------------------- pandas path vs the duckdb path

class _cfg:
    """A stand-in for the ./config.py module, pointing at a temporary directory.

    `lib/metadata.py` imports `config` at module level, so a test replaces the
    module attribute with one of these. It therefore has to carry the DuckDB
    settings and `connect` as well as the paths; `connect` spills into the
    temporary directory rather than into the package.
    """

    DUCKDB_MEMORY_LIMIT = "1GB"
    DUCKDB_THREADS = 1

    def connect(self, memory_limit: str = DUCKDB_MEMORY_LIMIT,
                threads: int = DUCKDB_THREADS, preserve_order: bool = False):
        import duckdb

        self.DUCKDB_TMP.mkdir(parents=True, exist_ok=True)
        con = duckdb.connect()
        con.execute(f"SET memory_limit='{memory_limit}'")
        con.execute(f"SET threads={threads}")
        con.execute(
            f"SET preserve_insertion_order={'true' if preserve_order else 'false'}")
        con.execute(f"SET temp_directory='{self.DUCKDB_TMP.as_posix()}'")
        return con

    def __init__(self, tmp_path: Path):
        self.REPO = tmp_path
        self.PKG = tmp_path
        self.DATA_IN = tmp_path
        self.EXT = tmp_path
        self.REPO_V2 = tmp_path
        self.REPO_V2_D050 = tmp_path
        self.REPO_V1 = tmp_path
        self.PIPELINE = tmp_path / "pipeline"
        self.EXHIBITS = tmp_path / "exhibits"
        self.SCORES_SOURCE = "repo"
        self.DUCKDB_TMP = tmp_path / "_duckdb_tmp"
        self.PIPELINE.mkdir(exist_ok=True)


def test_duckdb_path_equals_pandas_path(monkeypatch, tmp_path):
    monkeypatch.setattr(md, "config", _cfg(tmp_path))
    scores_p = tmp_path / "pagerank_scores.parquet"
    meta_p = tmp_path / "patent_meta.parquet"
    pq.write_table(pa.Table.from_pandas(make_scores(), preserve_index=False),
                   scores_p)
    pq.write_table(pa.Table.from_pandas(
        make_meta().drop(columns=["cpc_section", "cpc_group"]),
        preserve_index=False), meta_p)

    want = md.build_patents_metadata(md.load_scores(scores_p), md.load_meta(meta_p))
    got = md.build_base_arrow(scores_p, meta_p).to_pandas()

    assert list(got["publication_number"]) == list(want["publication_number"])
    for col in ("pr_pct", "cit_pct", "pct_div"):
        assert np.allclose(got[col].to_numpy(), want[col].to_numpy())
    for col in ("bare_number", "series", "kind", "cpc_section", "cpc_group"):
        assert [None if pd.isna(v) else v for v in got[col]] == \
               [None if pd.isna(v) else str(v) for v in want[col]]
    assert list(got["is_utility"]) == list(want["is_utility"])


# ----------------------------------------------------------------- the reader

def test_load_patents_reports_a_missing_product(monkeypatch, tmp_path):
    monkeypatch.setattr(md, "config", _cfg(tmp_path))
    with pytest.raises(FileNotFoundError):
        md.load_patents()


def test_load_patents_rejects_an_unknown_column(monkeypatch, tmp_path):
    cfg = _cfg(tmp_path)
    monkeypatch.setattr(md, "config", cfg)
    pq.write_table(pa.Table.from_pandas(make_scores(), preserve_index=False),
                   cfg.PIPELINE / "patents.parquet")
    assert list(md.load_patents(["pagerank"]).columns) == ["pagerank"]
    with pytest.raises(KeyError):
        md.load_patents(["not_a_column"])


def test_scores_source_pipeline_requires_the_product(monkeypatch, tmp_path):
    cfg = _cfg(tmp_path)
    cfg.SCORES_SOURCE = "pipeline"
    monkeypatch.setattr(md, "config", cfg)
    with pytest.raises(FileNotFoundError):
        md.scores_path()
    pq.write_table(pa.Table.from_pandas(make_scores(), preserve_index=False),
                   cfg.PIPELINE / "pagerank.parquet")
    assert md.scores_path() == cfg.PIPELINE / "pagerank.parquet"
