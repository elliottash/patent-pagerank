"""Node universe and edge list of the paper's main ("V2") citation graph.

The paper's Section 4 defines the graph as US granted patents citing US granted
patents. In the data that is the subset of ``data/citations_cat.parquet`` in
which both endpoints are US publications and neither endpoint is a published
application, with self-loops and duplicate pairs removed:

    both endpoints start with "US-"
    neither endpoint matches ^US-20\\d{7,}-      (a pre-grant application)
    citing != cited
    each (citing, cited) pair counted once

That predicate reproduces ``output/full_us_pagerank_us_only/us_only_edges.parquet``
exactly: 159,988,382 distinct edges over 12,017,632 nodes, 0 self-loops, 0
duplicates.

This module also provides

  * the DOCDB publication-number parser (series, kind code, bare number,
    is_utility), which is what makes the "12 million granted patents" of the
    paper 7.65 percent non-utility;
  * per-edge applicant and examiner flags from the DOCDB ``category`` field: a
    pair is applicant-origin iff any of its citation rows carries the token APP
    and examiner-origin iff any carries SEA;
  * the optional invention-level collapse, in which ordinary utility kind codes
    A, B1, B2, B3, C1 and C2 sharing a bare number are one invention and the
    invention's score is the maximum over its nodes
   .

Functions take and return pandas DataFrames, except the DuckDB builders, which
write parquet and return a dict of counts.
"""

from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402

# ------------------------------------------------------------------ constants

#: DOCDB category token marking an applicant-supplied citation (the IDS).
APPLICANT_TOKEN = "APP"
#: DOCDB category token marking a citation from the examiner's search report.
EXAMINER_TOKEN = "SEA"

#: Kind codes that denote the same utility invention and are merged by the
#: optional invention-level collapse. C1/C2 are reexamination certificates,
#: B1/B2/B3 are grants with and without a pre-grant publication.
COLLAPSIBLE_KINDS = ("A", "B1", "B2", "B3", "C1", "C2")

#: Series letter prefix in the publication number -> patent series.
SERIES_BY_PREFIX = {
    "": "utility",
    "D": "design",
    "PP": "plant",
    "RE": "reissue",
    "H": "sir",          # statutory invention registration
    "T": "defensive",    # defensive publication
}
SERIES_VALUES = ("utility", "design", "plant", "reissue", "sir", "defensive", "other")

#: A DOCDB US publication number: US, an optional series prefix, digits, kind code.
_PUB_RE = re.compile(r"^US-(D|PP|RE|H|T)?0*(\d+)-([A-Z]\d?)$")
#: A pre-grant application publication, e.g. US-20050123456-A1.
_APPLICATION_RE = re.compile(r"^US-20\d{7,}-")

# SQL fragments. Kept as module constants so the pipeline scripts and the tests
# use literally the same predicate.
_PUB_SQL_PAT = "'^US-(D|PP|RE|H|T)?0*([0-9]+)-([A-Z][0-9]?)$'"
_APPLICATION_SQL_PAT = r"'^US-20[0-9]{7,}-'"


# ----------------------------------------------------------- edge predicate

def is_us_grant(pub: object) -> bool:
    """True iff ``pub`` is a US granted-patent publication number.

    The predicate is exactly the one applied to build the V2 edge list: the
    string starts with "US-" and is not a pre-grant application publication.
    """
    if pub is None or (isinstance(pub, float) and np.isnan(pub)):
        return False
    text = str(pub)
    return text.startswith("US-") and _APPLICATION_RE.match(text) is None


def edge_predicate_sql(citing: str, cited: str) -> str:
    """SQL for the V2 edge filter over columns ``citing`` and ``cited``.

    Both endpoints US grants, neither a pre-grant application, no self-loop, no
    null. De-duplication is done by the GROUP BY of the caller.
    """
    return (
        f"{citing} IS NOT NULL AND {cited} IS NOT NULL "
        f"AND starts_with({citing}, 'US-') AND starts_with({cited}, 'US-') "
        f"AND NOT regexp_matches({citing}, {_APPLICATION_SQL_PAT}) "
        f"AND NOT regexp_matches({cited}, {_APPLICATION_SQL_PAT}) "
        f"AND {citing} <> {cited}"
    )


# ------------------------------------------------------- kind-code parsing

def parse_publication_number(pub: object) -> dict:
    """Split a DOCDB publication number into bare number, series, kind.

    ``bare_number`` keeps the series letter, so the 2018 design patent
    US-D815778-S gives "D815778" and the 1906 utility patent US-815778-A gives
    "815778"; without that the two collide (./patches/patent_names_series_fix.diff).
    Unparseable numbers get series "other" and a null bare number.
    """
    text = "" if pub is None else str(pub)
    m = _PUB_RE.match(text)
    if m is None:
        return {"bare_number": None, "series": "other", "kind": None,
                "is_utility": False}
    prefix = m.group(1) or ""
    digits = m.group(2)
    series = SERIES_BY_PREFIX.get(prefix, "other")
    return {
        "bare_number": prefix + digits,
        "series": series,
        "kind": m.group(3),
        "is_utility": series == "utility",
    }


def parse_publication_numbers(pubs) -> pd.DataFrame:
    """Vectorised :func:`parse_publication_number` over a Series or sequence.

    Returns a DataFrame indexed like the input with columns bare_number,
    series, kind, is_utility.
    """
    s = pd.Series(pubs, dtype="string") if not isinstance(pubs, pd.Series) \
        else pubs.astype("string")
    ex = s.str.extract(_PUB_RE)
    ex.columns = ["prefix", "digits", "kind"]
    matched = ex["digits"].notna()
    prefix = ex["prefix"].fillna("")
    out = pd.DataFrame(index=s.index)
    out["bare_number"] = (prefix + ex["digits"].fillna("")).where(matched)
    series = prefix.map(SERIES_BY_PREFIX).astype("string")
    out["series"] = series.where(matched, other="other").fillna("other")
    out["kind"] = ex["kind"].where(matched)
    out["is_utility"] = (out["series"] == "utility").fillna(False)
    return out


def _series_case_sql(col: str) -> str:
    """SQL CASE mapping a publication number to its series."""
    pre = f"regexp_extract({col}, {_PUB_SQL_PAT}, 1)"
    whens = " ".join(
        f"WHEN {pre} = '{p}' THEN '{s}'" for p, s in SERIES_BY_PREFIX.items() if p
    )
    return (
        f"CASE WHEN NOT regexp_matches({col}, {_PUB_SQL_PAT}) THEN 'other' "
        f"WHEN {pre} = '' THEN 'utility' {whens} ELSE 'other' END"
    )


def node_columns_sql(col: str) -> str:
    """SQL select-list computing bare_number, series, kind, is_utility."""
    series = _series_case_sql(col)
    return (
        f"CASE WHEN regexp_matches({col}, {_PUB_SQL_PAT}) "
        f"THEN regexp_extract({col}, {_PUB_SQL_PAT}, 1) "
        f"|| regexp_extract({col}, {_PUB_SQL_PAT}, 2) END AS bare_number, "
        f"{series} AS series, "
        f"CASE WHEN regexp_matches({col}, {_PUB_SQL_PAT}) "
        f"THEN regexp_extract({col}, {_PUB_SQL_PAT}, 3) END AS kind, "
        f"({series} = 'utility') AS is_utility"
    )


# ------------------------------------------------------------ graph builders

def build_nodes(con, out_path: Path, log=print) -> dict:
    """Write nodes.parquet: the V2 node universe with its kind-code columns.

    The universe is the set of endpoints of the filtered citation pairs, which
    is what the repository's graph builder produces. ``node_idx`` is assigned by
    ascending publication number, so it is deterministic and independent of the
    scan order.
    """
    cat = config.CITATIONS_CAT.as_posix()
    pred = edge_predicate_sql("citing_publication_number", "cited_publication_number")
    t0 = time.time()
    # The two endpoint columns are reduced separately and then unioned. Doing it
    # in one UNION ALL subquery makes DuckDB build a 706 M-row distinct in a
    # single operator and exhaust the 6 GB limit; this way each side is a 353 M
    # -> 10 M aggregate and the union is a 20 M -> 12 M aggregate.
    for name, col in (("_cit", "citing_publication_number"),
                      ("_ctd", "cited_publication_number")):
        con.execute(
            f"""CREATE OR REPLACE TABLE {name} AS
                SELECT DISTINCT {col} AS publication_number
                FROM read_parquet('{cat}') WHERE {pred}"""
        )
        k = con.execute(f"SELECT count(*) FROM {name}").fetchone()[0]
        log(f"  distinct {col}: {k:,} ({time.time() - t0:.0f}s)")
    con.execute(
        """CREATE OR REPLACE TABLE _pubs AS
           SELECT publication_number FROM _cit
           UNION
           SELECT publication_number FROM _ctd"""
    )
    con.execute("DROP TABLE _cit")
    con.execute("DROP TABLE _ctd")
    con.execute(
        f"""
        CREATE OR REPLACE TABLE nodes AS
        SELECT publication_number,
               (row_number() OVER (ORDER BY publication_number) - 1)::INTEGER AS node_idx,
               {node_columns_sql('publication_number')}
        FROM _pubs
        """
    )
    con.execute("DROP TABLE _pubs")
    n = con.execute("SELECT count(*) FROM nodes").fetchone()[0]
    log(f"  node universe: {n:,} publication numbers ({time.time() - t0:.0f}s)")
    con.execute(
        f"""COPY (SELECT node_idx, publication_number, bare_number, series, kind,
                         is_utility
                  FROM nodes ORDER BY node_idx)
            TO '{out_path.as_posix()}' (FORMAT PARQUET)"""
    )
    composition = con.execute(
        """SELECT series, kind, count(*) AS n FROM nodes
           GROUP BY 1, 2 ORDER BY n DESC"""
    ).fetchdf()
    return {"n_nodes": int(n), "composition": composition}


def build_edges(con, out_path: Path, n_buckets: int = 8, log=print) -> dict:
    """Write edges.parquet: distinct V2 edges with applicant and examiner flags.

    ``con`` must already hold the table ``nodes`` written by :func:`build_nodes`.

    One DuckDB pass per hash bucket of the citing publication number, so that
    all rows of a pair land in the same bucket and each GROUP BY stays inside
    the 6 GB limit. An un-bucketed distinct pass over the 353 M citation rows
    exhausts the limit.

    A pair is applicant-origin iff any of its rows carries the token APP, and
    examiner-origin iff any carries SEA. PRS (a previous search report), TPO (a
    third-party observation) and UNKNOWN set neither flag.
    """
    cat = config.CITATIONS_CAT.as_posix()
    pred = edge_predicate_sql("citing_publication_number", "cited_publication_number")
    parts = out_path.parent / "_edge_parts"
    parts.mkdir(parents=True, exist_ok=True)
    for f in parts.iterdir():
        f.unlink()

    total = 0
    for i in range(n_buckets):
        t0 = time.time()
        part = parts / f"part_{i:02d}.parquet"
        con.execute(
            f"""
            COPY (
              SELECT a.node_idx AS src_idx, b.node_idx AS dst_idx,
                     max(CASE WHEN contains(e.category, '{APPLICANT_TOKEN}')
                              THEN 1 ELSE 0 END)::BOOLEAN AS is_applicant,
                     max(CASE WHEN contains(e.category, '{EXAMINER_TOKEN}')
                              THEN 1 ELSE 0 END)::BOOLEAN AS is_examiner
              FROM (SELECT citing_publication_number AS c,
                           cited_publication_number AS t,
                           category
                    FROM read_parquet('{cat}')
                    WHERE {pred}
                      AND hash(citing_publication_number) % {n_buckets} = {i}) e
              JOIN nodes a ON a.publication_number = e.c
              JOIN nodes b ON b.publication_number = e.t
              GROUP BY 1, 2
            ) TO '{part.as_posix()}' (FORMAT PARQUET)
            """
        )
        m = con.execute(
            f"SELECT count(*) FROM read_parquet('{part.as_posix()}')").fetchone()[0]
        total += m
        log(f"  edge bucket {i + 1}/{n_buckets}: {m:,} distinct pairs "
            f"({time.time() - t0:.0f}s)")

    # Written in (cited, citing) order, which is the row order of the CSR
    # transition matrix. That lets lib/pagerank.py stream the file straight
    # into the matrix instead of sorting 160 M edges in memory.
    con.execute(
        f"""COPY (SELECT * FROM read_parquet('{(parts / 'part_*.parquet').as_posix()}')
                  ORDER BY dst_idx, src_idx)
            TO '{out_path.as_posix()}' (FORMAT PARQUET)"""
    )
    stats = con.execute(
        f"""SELECT count(*) AS n_edges,
                   sum(CASE WHEN src_idx = dst_idx THEN 1 ELSE 0 END) AS n_self_loops,
                   sum(CASE WHEN is_applicant THEN 1 ELSE 0 END) AS n_applicant,
                   sum(CASE WHEN is_examiner THEN 1 ELSE 0 END) AS n_examiner,
                   sum(CASE WHEN is_applicant AND is_examiner THEN 1 ELSE 0 END) AS n_both,
                   sum(CASE WHEN NOT is_applicant AND NOT is_examiner THEN 1 ELSE 0 END)
                       AS n_neither
            FROM read_parquet('{out_path.as_posix()}')"""
    ).fetchdf().iloc[0].to_dict()
    stats = {k: int(v) for k, v in stats.items()}
    assert stats["n_edges"] == total, "bucket counts do not add up"
    for f in parts.iterdir():
        f.unlink()
    parts.rmdir()
    return stats


def load_edges(path: Path | None = None):
    """Read edges.parquet and return (src_idx, dst_idx) as int32 arrays."""
    import pyarrow.parquet as pq

    import pyarrow as pa

    path = path or (config.PIPELINE / "edges.parquet")
    pf = pq.ParquetFile(path)
    n = pf.metadata.num_rows
    # Stream into preallocated arrays. Reading the whole 160 M-row file into an
    # Arrow table first costs an extra 1.7 GB that the Arrow pool holds on to
    # afterwards; this way the transient is one record batch.
    src = np.empty(n, dtype=np.int32)
    dst = np.empty(n, dtype=np.int32)
    pos = 0
    for batch in pf.iter_batches(batch_size=4_000_000,
                                 columns=["src_idx", "dst_idx"]):
        k = batch.num_rows
        src[pos:pos + k] = batch.column("src_idx").to_numpy(zero_copy_only=False)
        dst[pos:pos + k] = batch.column("dst_idx").to_numpy(zero_copy_only=False)
        pos += k
        del batch
    assert pos == n, f"read {pos:,} of {n:,} edge rows"
    del pf
    pa.default_memory_pool().release_unused()
    return src, dst


# ------------------------------------------------------ invention collapse

def invention_label(nodes: pd.DataFrame) -> pd.Series:
    """Invention label of each node under the kind-code collapse.

    Nodes whose kind is one of A, B1, B2, B3, C1, C2 collapse onto their bare
    number; every other node is its own invention. Design, plant, reissue, SIR
    and defensive documents are never merged, and neither are the 1,273 numeric
    cores shared by a utility grant and an unrelated plant patent, because the
    series letter is part of the bare number.
    """
    collapsible = nodes["kind"].isin(COLLAPSIBLE_KINDS) & nodes["bare_number"].notna()
    return nodes["bare_number"].where(collapsible, other=nodes["publication_number"])


def collapse_scores(nodes: pd.DataFrame, score_cols: list[str]) -> pd.DataFrame:
    """Collapse node-level scores to invention level, taking the maximum.

    ``nodes`` must carry publication_number, bare_number, kind and the score
    columns. Returns one row per invention label.
    """
    frame = nodes.copy()
    frame["invention"] = invention_label(frame)
    return frame.groupby("invention", sort=False)[score_cols].max()


# ------------------------------------------------ degree-degree correlations

def neighbour_degree_sums(src: np.ndarray, dst: np.ndarray,
                          degree: np.ndarray, chunk: int = 20_000_000):
    """Per-node sum and count of the in-degree of a node's graph neighbours.

    ``src`` and ``dst`` are the citing and cited node indices of every edge and
    ``degree`` is in-degree by node index. Returns four arrays, each of length
    ``degree.size``:

      sum_citing, n_citing   over the nodes that cite this node (its citers)
      sum_cited,  n_cited    over the nodes this node cites

    ``sum_citing / n_citing`` is the average in-degree of a patent's citers,
    panel A of Figure A.9, and ``sum_cited / n_cited`` is the average
    in-degree of the patents it cites, panel B. The edge arrays are consumed in
    chunks so the float64 weight buffer never exceeds ``chunk`` elements, which
    keeps a 160-million-edge pass inside the audit's memory budget.
    """
    n = degree.size
    deg = np.asarray(degree, dtype="float64")
    sum_citing = np.zeros(n, dtype="float64")
    n_citing = np.zeros(n, dtype="int64")
    sum_cited = np.zeros(n, dtype="float64")
    n_cited = np.zeros(n, dtype="int64")
    m = src.size
    for start in range(0, m, chunk):
        s = src[start:start + chunk]
        d = dst[start:start + chunk]
        sum_citing += np.bincount(d, weights=deg[s], minlength=n)
        n_citing += np.bincount(d, minlength=n)
        sum_cited += np.bincount(s, weights=deg[d], minlength=n)
        n_cited += np.bincount(s, minlength=n)
    return sum_citing, n_citing, sum_cited, n_cited


def configuration_model_baseline(indegree: np.ndarray,
                                 outdegree: np.ndarray) -> dict:
    r"""Annealed directed configuration-model expectation of both A.11 panels.

    Rewiring every edge at random while preserving each node's in- and
    out-degree destroys degree-degree correlation, so the expected average
    neighbour in-degree stops depending on the focal node's degree:

        panel A   E[k_in of a citing neighbour] = sum_u k_in(u) k_out(u) / M
        panel B   E[k_in of a cited neighbour]  = sum_v k_in(v)^2 / M

    with M the edge count. This is the ensemble average of the static
    configuration model. It is NOT the time-respecting dynamic configuration
    model of Mariani, Medo and Lafond (2019), which rewires within
    (citing year, cited year) layers; the difference is the subject of audit
    finding ``age-adjust-mariani-4``.
    """
    kin = np.asarray(indegree, dtype="float64")
    kout = np.asarray(outdegree, dtype="float64")
    m = float(kin.sum())
    if m <= 0:
        raise ValueError("no edges: the in-degree sequence sums to zero")
    return {"panel_a": float((kin * kout).sum() / m),
            "panel_b": float((kin * kin).sum() / m),
            "n_edges": m}


def log_bin(focal: np.ndarray, value: np.ndarray, n_bins: int = 40,
            min_count: int = 5) -> pd.DataFrame:
    """Mean of ``value`` in ``n_bins`` equal-width bins of log10 ``focal``.

    Bins run from max(min focal, 1) to max focal, the bin centre is the
    geometric mean of its edges, and a bin with fewer than ``min_count``
    members is dropped. This is the binning of
    `the original research script 24_mariani_fig1_degree_degree.py`.
    """
    k = np.asarray(focal, dtype="float64")
    v = np.asarray(value, dtype="float64")
    keep = np.isfinite(k) & np.isfinite(v)
    k, v = k[keep], v[keep]
    if k.size == 0:
        return pd.DataFrame(columns=["x", "mean", "n"])
    edges = np.logspace(np.log10(max(k.min(), 1.0)), np.log10(k.max()), n_bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (k >= lo) & (k < hi)
        c = int(mask.sum())
        if c >= min_count:
            rows.append({"x": float(np.sqrt(lo * hi)),
                         "mean": float(v[mask].mean()), "n": c})
    return pd.DataFrame(rows, columns=["x", "mean", "n"])
