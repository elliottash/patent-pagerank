#!/usr/bin/env python3
"""metadata.py - patent metadata join and the paper's percentile columns.

What this module computes
-------------------------
1. The metadata join of ``scripts/03_fetch_metadata.py``: filing year, grant
   year, grant date, CPC code, CPC section and CPC group are attached to the
   PageRank scores from ``data/patent_meta.parquet``, left-joined on
   ``publication_number``. CPC section is the first character of the CPC code
   and CPC group its first four characters, exactly as script 03 derives them.
2. The percentile columns ``pr_pct``, ``cit_pct`` and ``pct_div`` of script 03,
   computed with AVERAGE ranks over ALL nodes of the graph, not over the
   utility subset:

       pr_pct  = rank_avg(pagerank) / N * 100
       cit_pct = rank_avg(indegree) / N * 100
       pct_div = pr_pct - cit_pct

   These feed Figure 2, Table 4, Table A.2 and the Section 6 mechanism
   statistic. An independent recomputation reproduced the stored columns this
   way to 1.4e-14 over all 12,017,632 rows.
3. ``load_patents(columns)`` : the one reader every downstream stage uses, so
   the schema does not depend on whether the scores came from the repository's
   stored solve or from the package's own solve.

Paper exhibits served: Figure 2, Table 4, Table A.2, and every exhibit that
selects on a technology field or a cohort year.

Functions take and return pandas DataFrames.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from lib import names as _names  # noqa: E402

def connect(preserve_order: bool = False):
    """duckdb connection with the audit's memory, thread and temp limits.

    A thin alias for ``config.connect``, kept because every module in this
    package reaches DuckDB through one function. ``preserve_order=True`` keeps
    duckdb's insertion-order guarantee, which the metadata join needs because
    the row order of the scores file is meaningful downstream (see
    ``build_base_arrow``).
    """
    return config.connect(preserve_order=preserve_order)


CPC_SECTIONS = tuple("ABCDEFGH")

META_COLUMNS = ["filing_year", "grant_year", "grant_date",
                "cpc_code", "cpc_section", "cpc_group"]


# ---------------------------------------------------------------- scores in

def scores_path() -> Path:
    """Where the PageRank scores come from.

    ``SCORES_SOURCE == 'pipeline'`` and an existing
    ``data/pipeline/pagerank.parquet`` select the package's own solve;
    otherwise the repository's stored V2 scores are used. Both carry the same
    columns, so nothing downstream changes.
    """
    cfg = config
    own = Path(cfg.PIPELINE) / "pagerank.parquet"
    repo = Path(cfg.REPO_V2) / "pagerank_scores.parquet"
    if getattr(cfg, "SCORES_SOURCE", "repo") == "pipeline":
        if not own.exists():
            raise FileNotFoundError(
                f"SCORES_SOURCE is 'pipeline' but {own} does not exist. "
                "Run pipeline/02_pagerank.py first.")
        return own
    if repo.exists():
        return repo
    return own


def load_scores(path: Path | None = None) -> pd.DataFrame:
    """publication_number, pagerank, outdegree, indegree for every node."""
    p = Path(path) if path is not None else scores_path()
    cols = set(pq.ParquetFile(p).schema_arrow.names)
    want = [c for c in ("publication_number", "pagerank", "outdegree", "indegree")
            if c in cols]
    df = pq.read_table(p, columns=want).to_pandas()
    df["publication_number"] = df["publication_number"].astype("string")
    return df


# ------------------------------------------------------------------- the join

def load_meta(path: Path | None = None) -> pd.DataFrame:
    """Read data/patent_meta.parquet and derive cpc_section and cpc_group.

    ``patent_meta.parquet`` stores ``cpc_section`` and ``cpc_group`` already;
    they are recomputed here from ``cpc_code`` so the derivation is visible and
    testable. On the V2 node set the recomputed values equal the stored ones.
    """
    cfg = config
    p = Path(path) if path is not None else Path(cfg.DATA_IN) / "patent_meta.parquet"
    df = pq.read_table(p, columns=["publication_number", "filing_year",
                                   "grant_year", "grant_date", "cpc_code"]).to_pandas()
    df["publication_number"] = df["publication_number"].astype("string")
    df["cpc_code"] = df["cpc_code"].astype("string")
    df["cpc_section"] = df["cpc_code"].str.slice(0, 1)
    df["cpc_group"] = df["cpc_code"].str.slice(0, 4)
    for c in ("filing_year", "grant_year", "grant_date"):
        df[c] = df[c].astype("Int64")
    return df


def attach_metadata(scores: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """Left-join metadata onto the scores, preserving the scores' row order."""
    out = scores.merge(meta, on="publication_number", how="left", sort=False)
    if len(out) != len(scores):
        raise ValueError(f"metadata join changed row count: {len(scores)} -> {len(out)}")
    return out


# ------------------------------------------------------------- percentiles

def average_rank(x) -> "pd.Series | object":
    """Average ranks of ``x``, ties sharing the mean of the ranks they span.

    This is polars' ``rank(method="average")`` and pandas' default, written out
    with numpy so it costs one sort and no DataFrame copy on 12M rows.
    """
    import numpy as np
    a = np.asarray(x, dtype="float64")
    n = a.size
    order = np.argsort(a, kind="stable")
    ranks = np.empty(n, dtype="float64")
    srt = a[order]
    # Boundaries of runs of equal values.
    start = np.flatnonzero(np.concatenate(([True], srt[1:] != srt[:-1])))
    end = np.concatenate((start[1:], [n]))
    avg = (start + end + 1) / 2.0            # mean of the 1-based ranks in the run
    ranks[order] = np.repeat(avg, end - start)
    return ranks


def add_percentiles(df: pd.DataFrame) -> pd.DataFrame:
    """Add pr_pct, cit_pct and pct_div, average ranks over all rows of ``df``.

    The universe is every row passed in. Script 03 computes these over all
    12,017,632 V2 nodes, design and plant documents included, so ``df`` must be
    the full node set for the values to match the paper.
    """
    n = len(df)
    df["pr_pct"] = average_rank(df["pagerank"].to_numpy()) / n * 100.0
    df["cit_pct"] = average_rank(df["indegree"].to_numpy()) / n * 100.0
    df["pct_div"] = df["pr_pct"] - df["cit_pct"]
    return df


def add_series_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add bare_number, series, kind and is_utility (see lib/names.py).

    When ``data/pipeline/nodes.parquet`` exists its columns are used instead,
    so the package has one definition of the node universe.
    """
    cfg = config
    nodes_p = Path(cfg.PIPELINE) / "nodes.parquet"
    if nodes_p.exists():
        cols = set(pq.ParquetFile(nodes_p).schema_arrow.names)
        want = [c for c in ("publication_number", "bare_number", "series",
                            "kind", "is_utility") if c in cols]
        nodes = pq.read_table(nodes_p, columns=want).to_pandas()
        nodes["publication_number"] = nodes["publication_number"].astype("string")
        out = df.merge(nodes, on="publication_number", how="left", sort=False)
        if len(out) != len(df):
            raise ValueError("nodes.parquet join changed the row count")
        missing = [c for c in ("bare_number", "series", "kind", "is_utility")
                   if c not in out.columns]
        if not missing:
            return out
        df = out
    return _names.add_name_columns(df)


# ---------------------------------------------------------------- the reader

def patents_path() -> Path:
    return Path(config.PIPELINE) / "patents.parquet"


def load_patents(columns: list[str] | None = None) -> pd.DataFrame:
    """Read data/pipeline/patents.parquet, optionally a subset of columns.

    The schema is the same whichever SCORES_SOURCE produced the scores.
    """
    p = patents_path()
    if not p.exists():
        raise FileNotFoundError(
            f"{p} not found. Run pipeline/03_metadata.py and "
            "pipeline/04_age_adjust.py first.")
    if columns is not None:
        have = set(pq.ParquetFile(p).schema_arrow.names)
        unknown = [c for c in columns if c not in have]
        if unknown:
            raise KeyError(f"patents.parquet has no column(s): {unknown}")
    return pq.read_table(p, columns=columns).to_pandas()


def build_patents_metadata(scores: pd.DataFrame | None = None,
                           meta: pd.DataFrame | None = None) -> pd.DataFrame:
    """Scores + metadata + percentiles + series columns, in one call.

    The pure-pandas path. It is the definition the fixture tests exercise; the
    full 12M-row run uses ``build_base_duckdb``, which computes the same
    columns without materialising the 22M-row metadata table in pandas.
    """
    if scores is None:
        scores = load_scores()
    if meta is None:
        meta = load_meta()
    df = attach_metadata(scores, meta)
    df = add_percentiles(df)
    df = add_series_columns(df)
    return df


# SQL that reproduces the join and the series columns. Kept next to the pandas
# path above so the two definitions can be read side by side; a fixture test
# checks that they agree row for row.
_BASE_SQL = """
SELECT
  s.publication_number,
  s.pagerank,
  s.outdegree,
  s.indegree,
  m.filing_year,
  m.grant_year,
  m.grant_date,
  m.cpc_code,
  substr(m.cpc_code, 1, 1)                                   AS cpc_section,
  substr(m.cpc_code, 1, 4)                                   AS cpc_group,
  nullif(
    regexp_extract(s.publication_number, '^US-(D|PP|RE|H|T)?', 1)
    || regexp_replace(
         regexp_extract(s.publication_number,
                        '^US-(?:D|PP|RE|H|T)?0*([A-Z]*[0-9]+)-', 1),
         '^[A-Z]+', ''),
    '')                                                      AS bare_number,
  CASE regexp_extract(s.publication_number, '^US-([A-Z]+)', 1)
       WHEN ''   THEN 'utility'
       WHEN 'D'  THEN 'design'
       WHEN 'PP' THEN 'plant'
       WHEN 'RE' THEN 'reissue'
       WHEN 'H'  THEN 'sir'
       WHEN 'T'  THEN 'defensive'
       ELSE 'other' END                                      AS series,
  nullif(regexp_extract(s.publication_number, '-([A-Z0-9]+)$', 1), '') AS kind,
  regexp_matches(s.publication_number, '^US-[0-9]')          AS is_utility
FROM (SELECT *, row_number() OVER () AS _rn FROM read_parquet(?)) AS s
LEFT JOIN read_parquet(?) AS m USING (publication_number)
ORDER BY s._rn
"""


def build_base_arrow(scores_file: Path | None = None,
                     meta_file: Path | None = None):
    """The 12M-row path: join and series columns in duckdb, percentiles in numpy.

    Returns a pyarrow Table with the same columns as
    ``build_patents_metadata``. duckdb streams the join and the result is never
    converted to pandas, which keeps the peak resident size of the stage inside
    the audit's 6 GB per-process budget. Rows come back in the row order of
    the scores file (``ORDER BY s._rn``); the package's own ``pagerank.parquet``
    is written in publication-number order, so the product is byte-stable
    across runs. Every consumer joins on ``publication_number``, so the order
    carries no meaning, with one exception: the published Figure 6 binning is
    order-dependent, and ``lib/section3.stored_row_order`` restores the
    repository table's order for it rather than this one.
    """
    import numpy as np
    import pyarrow as pa

    cfg = config
    s = str(Path(scores_file) if scores_file is not None else scores_path())
    m = str(Path(meta_file) if meta_file is not None
            else Path(cfg.DATA_IN) / "patent_meta.parquet")
    con = connect(preserve_order=True)
    try:
        res = con.execute(_BASE_SQL, [s, m])
        # duckdb renamed fetch_arrow_table() to to_arrow_table(); support both.
        tbl = (res.to_arrow_table() if hasattr(res, "to_arrow_table")
               else res.fetch_arrow_table())
    finally:
        con.close()

    n = tbl.num_rows
    pr = average_rank(tbl.column("pagerank").to_numpy(zero_copy_only=False)) / n * 100.0
    cit = average_rank(tbl.column("indegree").to_numpy(zero_copy_only=False)) / n * 100.0
    tbl = tbl.append_column("pr_pct", pa.array(pr))
    tbl = tbl.append_column("cit_pct", pa.array(cit))
    tbl = tbl.append_column("pct_div", pa.array(pr - cit))
    del pr, cit
    return tbl


# ------------------------------------------------- graph coverage (A.23/A.24)

def graph_coverage_by_filing_year(min_year: int | None = None,
                                  max_year: int | None = None) -> pd.DataFrame:
    """US grants per filing year, in the citation graph and in the full corpus.

    The V2 node set is the set of endpoints of the US-grant-to-US-grant edge
    list, so a grant that neither cites nor is cited is never a node. This
    counts, per filing year, the US grants in ``data/patent_meta.parquet``
    (the corpus) and the subset that are graph nodes, so the data-quality
    check of Figures A.21 and A.22 can print the denominator it is conditional
    on. "US grant" is the audited predicate: the publication number starts with
    "US-" and does not match ``^US-20\\d{7,}-`` (a published application).

    ``min_year`` and ``max_year`` bound the filing year; either may be None for
    no bound. Grants with no filing year are returned in a single row with
    ``filing_year`` missing, so the caller can report the whole corpus as well
    as the plotted window.

    Returns columns filing_year, n_corpus, n_graph, coverage (a share).
    """
    cfg_ = config
    meta_p = Path(cfg_.DATA_IN) / "patent_meta.parquet"
    scores_p = scores_path()
    bounds = ""
    if min_year is not None:
        bounds += f" AND (filing_year IS NULL OR filing_year >= {int(min_year)})"
    if max_year is not None:
        bounds += f" AND (filing_year IS NULL OR filing_year <= {int(max_year)})"
    con = connect()
    try:
        df = con.execute(f"""
            WITH corpus AS (
              SELECT publication_number, filing_year
              FROM read_parquet('{meta_p.as_posix()}')
              WHERE publication_number LIKE 'US-%'
                AND NOT regexp_matches(publication_number, '^US-20\\d{{7,}}-')
                {bounds}
            ),
            nodes AS (
              SELECT publication_number
              FROM read_parquet('{scores_p.as_posix()}')
            )
            SELECT c.filing_year               AS filing_year,
                   count(*)                    AS n_corpus,
                   count(n.publication_number) AS n_graph
            FROM corpus c
            LEFT JOIN nodes n USING (publication_number)
            GROUP BY 1
            ORDER BY 1
        """).df()
    finally:
        con.close()
    df["filing_year"] = pd.to_numeric(df["filing_year"]).astype("Int64")
    df["coverage"] = df["n_graph"] / df["n_corpus"]
    return df


# ------------------------------------------ section x decade sample (A.17/A.18)

def section_decade_sample(min_year: int = 1900,
                          max_year: int = 2019) -> pd.DataFrame:
    """The CPC section by filing decade sample of Figures A.15 and A.16.

    The filters of `the original research script 21_industry_dynamics.py` (its lines 61-62
    and 88-92): US grants of the V2 node set with a filing year in the window,
    a CPC section in A to H and a non-missing cohort-mean-rescaled PageRank.
    On the current metadata this is 9,852,735 patents over twelve filing
    decades; the published figures were drawn before the 13 June metadata
    rebuild and covered 7,703,779 patents over six.

    Returns publication-level rows with pagerank, adj_pagerank
    (``pr_rescaled_mean``), filing_year, cpc_section and decade.
    """
    df = load_patents(["filing_year", "cpc_section", "pagerank",
                       "pr_rescaled_mean"])
    df = df.rename(columns={"pr_rescaled_mean": "adj_pagerank"})
    df = df.dropna(subset=["filing_year", "cpc_section", "adj_pagerank"]).copy()
    df["filing_year"] = df["filing_year"].astype(int)
    df = df[(df["filing_year"] >= int(min_year))
            & (df["filing_year"] <= int(max_year))]
    df = df[df["cpc_section"].isin(CPC_SECTIONS)]
    df["decade"] = (df["filing_year"] // 10) * 10
    return df


def top_k_first_mask(values, k: int):
    """Boolean mask of the ``k`` largest values, ties broken by row order.

    This is pandas' ``rank(ascending=False, method="first") <= k`` without the
    12-million-element intermediate rank vector: missing values never qualify,
    and among equal values the earlier row wins, because the sort is stable.
    Used wherever an exhibit takes a global top-k set, for example the top
    0.5 percent of each metric in Figure A.10.
    """
    import numpy as np

    v = np.asarray(values, dtype="float64")
    mask = np.zeros(v.size, dtype=bool)
    if k <= 0:
        return mask
    pos = np.flatnonzero(np.isfinite(v))
    if pos.size == 0:
        return mask
    order = np.argsort(-v[pos], kind="stable")[:k]
    mask[pos[order]] = True
    return mask
