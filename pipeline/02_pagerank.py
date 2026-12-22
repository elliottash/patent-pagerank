#!/usr/bin/env python3
"""Stage 02: solve PageRank on the V2 graph at d = 0.85 and at d = 0.5.

Reads ``data/pipeline/{nodes,edges}.parquet`` and writes

    data/pipeline/pagerank.parquet        publication_number, pagerank,
                                          indegree, outdegree   (d = 0.85)
    data/pipeline/pagerank_d050.parquet   the same at d = 0.5

and a run summary (iterations, residual, runtime) to
``data/pipeline/pagerank_summary.json``.

This is the paper's equation (1). The solver is lib/pagerank.py, a sparse power
iteration; dangling mass is spread uniformly over all nodes.

The transition matrix is built once and reused for both damping values.

No arguments. Writes only under data/pipeline/.
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from lib import pagerank as pr

T0 = time.time()

RUNS = [
    ("pagerank.parquet", config.DAMPING, config.PIPELINE, 29),
    ("pagerank_d050.parquet", config.DAMPING_ALT, config.PIPELINE, 14),
]


def log(*a) -> None:
    print(f"[{time.time() - T0:8.1f}s]", *a, flush=True)


def main() -> int:
    """Run this stage end to end and write its products to data/pipeline/."""
    config.ensure_dirs()
    # nodes.parquet is written in node_idx order, so no sort is needed and the
    # 12 M publication numbers are not held while the graph is in memory.
    n_nodes = pq.ParquetFile(config.PIPELINE / "nodes.parquet").metadata.num_rows
    config.check_total("nodes", n_nodes, config.N_NODES)
    log(f"nodes {n_nodes:,}")

    edges_path = config.PIPELINE / "edges.parquet"
    n_edges = pq.ParquetFile(edges_path).metadata.num_rows
    log(f"edges {n_edges:,}")
    config.check_total("edges", n_edges, config.N_EDGES)
    log("building the transition matrix")
    M, indeg, outdeg, dangling_idx = pr.build_transition_csr_streaming(
        edges_path, n_nodes, log=log)
    gc.collect()
    assert M.nnz == n_edges
    config.check_total("dangling nodes", len(dangling_idx), config.N_DANGLING)

    results = {}
    scores = {}
    for out_name, damping, _, expected_iters in RUNS:
        log(f"PageRank d={damping}, tol={config.TOL}")
        res = pr.pagerank_from_csr(M, indeg, outdeg, dangling_idx,
                                   damping=damping, log=log)
        assert res.converged, f"did not converge at d={damping}"
        if res.iterations != expected_iters:
            log(f"  WARNING: {res.iterations} iterations, expected {expected_iters}")
        scores[out_name] = res.scores
        results[out_name] = {**res.summary(),
                             "expected_iterations": expected_iters,
                             }
        del res
        gc.collect()

    indegree, outdegree = indeg, outdeg
    del M, dangling_idx
    gc.collect()

    pubs = pq.read_table(config.PIPELINE / "nodes.parquet",
                         columns=["publication_number"])["publication_number"] \
        .combine_chunks()
    for out_name in list(scores):
        out_path = config.PIPELINE / out_name
        pq.write_table(
            pa.table({
                "publication_number": pubs,
                "pagerank": pa.array(scores.pop(out_name)),
                "indegree": pa.array(indegree),
                "outdegree": pa.array(outdegree),
            }),
            out_path,
        )
        log(f"  wrote {out_path}")
    del pubs, indegree, outdegree, indeg, outdeg, scores
    gc.collect()

    (config.PIPELINE / "pagerank_summary.json").write_text(
        json.dumps(results, indent=2, default=str) + "\n")
    log(f"done in {time.time() - T0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
