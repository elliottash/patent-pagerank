#!/usr/bin/env python3
"""Stage 04: the analysis sample and the scores reported in the paper.

Reads ``data/pipeline/patents.parquet`` (stage 03) and writes
``data/pipeline/scores.parquet``: one row per analysis-eligible US utility
grant (9,347,886 in the paper's build) with

    num, publication_number, grant_date, grant_year, filing_year, cpc_code,
    cpc_section, pagerank, indegree (forward citations), outdegree,
    R_p, R_c                  PageRank and forward citations, z-scored among
                              grants issued in the same calendar month
    pr_rescaled_mean          PageRank / mean PageRank of the filing year
    pr_rescaled_mean_tech     PageRank / mean PageRank of the filing year x CPC
                              section cell (empty if the cell has < 20 grants);
                              the paper's age-and-field measure

Sample rule (paper, Section 4):
  * one ordinary utility grant per patent number: kind A, or B1/B2 granted on or
    after 2 January 2001 (before 2001, B1/B2 mark reexamination certificates);
  * granted in 1947 or later, when US grants begin to cite US grants;
  * the grant month has at least 1,000 such grants, at least 1/15 of them have
    a forward citation, and PageRank's coefficient of variation that month is
    at least 0.1. No minimum number of citations per patent.

Every citation and every patent stays in the graph (stages 01-02); the rule
only decides which patents are ranked.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from lib import age_adjust as aa  # noqa: E402

T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def month_moments(x: np.ndarray, starts: np.ndarray, lengths: np.ndarray):
    """Mean and sd (ddof 1) of ``x`` within each contiguous grant-month block."""
    x = np.asarray(x, dtype=float)
    means = np.add.reduceat(x, starts) / lengths
    centered = x - np.repeat(means, lengths)
    var = np.add.reduceat(centered * centered, starts) / np.maximum(lengths - 1, 1)
    return np.repeat(means, lengths), np.repeat(np.sqrt(var), lengths)


def main() -> None:
    src = config.PIPELINE / "patents.parquet"
    out = config.PIPELINE / "scores.parquet"
    con = config.connect(preserve_order=True)
    d = con.execute(f"""
        SELECT CAST(bare_number AS BIGINT) AS num, publication_number, grant_date,
               grant_year, filing_year, cpc_code, cpc_section, pagerank,
               indegree, outdegree
        FROM read_parquet('{src.as_posix()}')
        WHERE series = 'utility' AND grant_date > 0
          AND (kind = 'A' OR (kind IN ('B1', 'B2') AND grant_date >= 20010102))
        QUALIFY row_number() OVER (PARTITION BY bare_number
                                   ORDER BY grant_date, publication_number) = 1
           AND grant_year >= {config.GRANT_YEAR_MIN}
        ORDER BY grant_date, num""").df()
    con.close()
    n = len(d)
    log(f"ordinary utility grants from {config.GRANT_YEAR_MIN}: {n:,}")

    p = d["pagerank"].to_numpy(dtype=float)
    c = d["indegree"].to_numpy(dtype=float)
    month = d["grant_date"].to_numpy() // 100
    starts = np.r_[0, np.flatnonzero(month[1:] != month[:-1]) + 1]
    lengths = np.diff(np.r_[starts, n])

    mp, sp = month_moments(p, starts, lengths)
    mc, sc = month_moments(c, starts, lengths)
    size = np.repeat(lengths, lengths)
    cited = np.repeat(np.add.reduceat((c > 0).astype(np.int64), starts), lengths)
    cv = np.divide(sp, mp, out=np.zeros_like(sp), where=mp > 0)
    need = np.ceil(size * config.MINIMUM_CITED_FRACTION).astype(np.int64)
    ok = ((size >= config.CALENDAR_MIN_PEERS) & (cited >= need)
          & (cv >= config.PAGERANK_CV_MIN) & (sc > 0) & (sp > 0))
    d["R_p"] = np.divide(p - mp, sp, out=np.full(n, np.nan), where=sp > 0)
    d["R_c"] = np.divide(c - mc, sc, out=np.full(n, np.nan), where=sc > 0)
    d = d[ok].reset_index(drop=True)
    log(f"analysis sample: {len(d):,} grants ({n - len(d):,} in months that fail the rule)")
    config.check_total("analysis sample", len(d), config.N_ANALYSIS)

    # Age and age-and-field rescalings, computed within the analysis sample.
    aa.cohort_rescale(d, copy=False)
    aa.cell_rescale(d, copy=False)
    d = d.drop(columns=["pr_lz_score", "pr_cohort_pct"])
    d = d.sort_values("num", kind="stable").reset_index(drop=True)
    pq.write_table(pa.Table.from_pandas(d, preserve_index=False), out,
                   compression="zstd")
    log(f"wrote {out} ({len(d):,} rows)")


if __name__ == "__main__":
    main()
