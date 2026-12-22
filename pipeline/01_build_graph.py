#!/usr/bin/env python3
"""Stage 01: build the V2 node universe and edge list.

Reads ``data/citations_cat.parquet`` (353,362,974 citation rows with the DOCDB
category string) and writes

    data/pipeline/nodes.parquet   node_idx, publication_number, bare_number,
                                  series, kind, is_utility
    data/pipeline/edges.parquet   src_idx (citing), dst_idx (cited),
                                  is_applicant, is_examiner

This is the graph behind every exhibit in the paper (Section 4). The audited
totals of the paper's build are checked at the end of the run: 12,017,632 nodes, 159,988,382
distinct edges, 0 self-loops, 100,186,326 applicant-origin and 57,591,166
examiner-origin edges.

No arguments. Reads the repository read-only, writes only under
data/pipeline/.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from lib import graph

T0 = time.time()


def log(*a) -> None:
    print(f"[{time.time() - T0:8.1f}s]", *a, flush=True)


def main() -> int:
    """Run this stage end to end and write its products to data/pipeline/."""
    config.ensure_dirs()
    out_nodes = config.PIPELINE / "nodes.parquet"
    out_edges = config.PIPELINE / "edges.parquet"

    # 3.5 GB rather than the package default of 6 GB: DuckDB's limit governs its
    # buffer manager only, and at 6 GB this stage peaks at 7.8 GB resident. At
    # 3.5 GB the whole process stays under the 6 GB budget and the run is no
    # slower, because every operator here already spills to DUCKDB_TMP.
    con = config.connect(memory_limit="3500MB")
    log(f"reading {config.CITATIONS_CAT}")

    log("building the node universe")
    node_stats = graph.build_nodes(con, out_nodes, log=log)
    composition = node_stats.pop("composition")
    log("node composition by series:")
    by_series = composition.groupby("series", as_index=False)["n"].sum() \
        .sort_values("n", ascending=False)
    for _, r in by_series.iterrows():
        log(f"    {r.series:<10s} {int(r.n):>12,}")

    log("building the edge list")
    edge_stats = graph.build_edges(con, out_edges, log=log)
    for k, v in edge_stats.items():
        log(f"    {k:<14s} {v:>14,}")
    con.close()

    n_nodes = node_stats["n_nodes"]
    config.check_total("nodes", n_nodes, config.N_NODES)
    config.check_total("edges", edge_stats["n_edges"], config.N_EDGES)
    assert edge_stats["n_self_loops"] == 0
    config.check_total("applicant edges", edge_stats["n_applicant"], config.N_EDGES_APPLICANT)
    config.check_total("examiner edges", edge_stats["n_examiner"], config.N_EDGES_EXAMINER)

    summary = {"n_nodes": n_nodes, **edge_stats,
               "series_counts": {r.series: int(r.n) for _, r in by_series.iterrows()},
               "kind_counts": {f"{r.series}/{r.kind}": int(r.n)
                               for _, r in composition.iterrows()},
               "runtime_seconds": round(time.time() - T0, 1)}
    (config.PIPELINE / "graph_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n")
    log(f"wrote {out_nodes}")
    log(f"wrote {out_edges}")
    log(f"done in {time.time() - T0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
