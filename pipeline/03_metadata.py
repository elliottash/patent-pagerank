#!/usr/bin/env python3
"""03_metadata.py - join patent metadata onto the PageRank scores.

Reproduces ``scripts/03_fetch_metadata.py`` offline: it reads the PageRank
scores, left-joins ``data/patent_meta.parquet`` on ``publication_number``,
derives CPC section and group, computes the average-rank percentile columns
``pr_pct``, ``cit_pct`` and ``pct_div`` over ALL nodes, and adds the series
columns of ``lib/names.py``.

Writes exactly one product: ``data/pipeline/patents.parquet``. Stage 04 adds
the age-adjustment columns to the same file.

No arguments. Runs from any working directory.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

import config  # noqa: E402
from lib import metadata as md  # noqa: E402

T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


COLUMNS = [
    "publication_number", "pagerank", "outdegree", "indegree",
    "filing_year", "grant_year", "grant_date",
    "cpc_code", "cpc_section", "cpc_group",
    "pr_pct", "cit_pct", "pct_div",
    "bare_number", "series", "kind", "is_utility",
]


def main() -> None:
    """Run this stage end to end and write its products to data/pipeline/."""
    out_dir = Path(config.PIPELINE)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "patents.parquet"

    src = md.scores_path()
    log(f"scores from {src}")

    tbl = md.build_base_arrow(src)
    log(f"joined {tbl.num_rows:,} nodes, percentiles computed over all nodes")

    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    log("  rows with a filing year: "
        f"{tbl.num_rows - tbl.column('filing_year').null_count:,}")
    counts = pc.value_counts(tbl.column("series"))
    log("  series composition: " + ", ".join(
        f"{d['values']}={d['counts']:,}" for d in counts.to_pylist()))
    log(f"  ordinary utility nodes: {pc.sum(tbl.column('is_utility')).as_py():,}")

    tbl = tbl.select(COLUMNS)
    pq.write_table(tbl, out_path, compression="zstd")
    log(f"wrote {out_path} ({tbl.num_rows:,} rows, {tbl.num_columns} columns)")


if __name__ == "__main__":
    main()
