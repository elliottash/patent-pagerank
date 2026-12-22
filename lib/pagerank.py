"""PageRank power iteration with the production semantics of the repository.

This implements the paper's equation (1) (Section 4):

    r = (1 - d) / N  +  d * ( M r  +  (sum of rank on dangling nodes) / N )

with

  * uniform teleport 1/N,
  * the mass sitting on dangling nodes (no outgoing citations) redistributed
    uniformly every iteration,
  * column-stochastic weights 1 / outdegree(citing) held as float32 in a CSR
    matrix, and a float64 rank vector,
  * convergence on the absolute L1 change, tolerance 1e-6, at most 200
    iterations.

Those are exactly the semantics of ``lib/large_pagerank.py`` in the repository,
which the audit read line by line; this module is written independently of it so
that agreement between the two is evidence, not a shared bug.

There are two builders for the transition matrix.
:func:`build_transition_csr` takes the edge list in memory and lets scipy's COO
counting sort order it. :func:`build_transition_csr_streaming` reads the edge
parquet written by pipeline/01_build_graph.py, which is already in
(cited, citing) order, and fills the CSR arrays directly; that is what keeps the
160 M-edge solve under the 6 GB budget. A fixture test asserts the two give
bit-identical matrices. In both, the link weights are float32 values widened to
float64 once, rather than widened by scipy inside every matvec.

Verification: on the V2 graph this reproduces
``output/full_us_pagerank_us_only/pagerank_scores.parquet`` to a maximum absolute
difference of 1.4e-20.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402


@dataclass
class PageRankResult:
    """Scores and the convergence diagnostics the paper reports."""

    scores: np.ndarray          # float64, length n_nodes, sums to 1
    indegree: np.ndarray        # int64, forward citations from other US grants
    outdegree: np.ndarray       # int64, backward citations to US grants
    iterations: int
    final_delta: float
    n_dangling: int
    mass: float
    damping: float
    tol: float
    converged: bool
    delta_history: list = field(default_factory=list)

    def summary(self) -> dict:
        return {
            "damping": self.damping,
            "tol": self.tol,
            "iterations": self.iterations,
            "final_delta": self.final_delta,
            "converged": self.converged,
            "n_nodes": int(len(self.scores)),
            "n_dangling": self.n_dangling,
            "mass": self.mass,
        }


def bincount_chunked(a: np.ndarray, minlength: int,
                     chunk: int = 20_000_000) -> np.ndarray:
    """np.bincount in chunks, returning an int64 count vector.

    np.bincount widens its input to the platform integer type, which on the
    160 M-edge list means a 1.3 GB temporary copy of an int32 array. Counting in
    chunks caps that temporary at ``chunk`` elements.
    """
    counts = np.zeros(minlength, dtype=np.int64)
    for start in range(0, len(a), chunk):
        part = np.bincount(a[start:start + chunk], minlength=minlength)
        counts += part
        del part
    return counts


def build_transition_csr(src: np.ndarray, dst: np.ndarray, n_nodes: int):
    """Build the column-stochastic transition matrix M and the degree vectors.

    ``src`` is the citing node, ``dst`` the cited node, so rank flows from citing
    to cited and M[dst, src] = 1 / outdegree(src). Weights are float32, matching
    the production engine.

    Returns (M, indegree int64, outdegree int64, dangling_idx int32).
    """
    outdeg = bincount_chunked(src, n_nodes)
    indeg = bincount_chunked(dst, n_nodes)
    dangling_idx = np.flatnonzero(outdeg == 0).astype(np.int32)

    # 1 / outdegree on each edge, rounded to float32 exactly as the production
    # engine does before it is stored in the CSR.
    inv = np.zeros(n_nodes, dtype=np.float32)
    nz = outdeg > 0
    inv[nz] = (1.0 / outdeg[nz]).astype(np.float32)
    weights = inv[src]
    del inv, nz

    # COO -> CSR. scipy's coo_tocsr is a counting sort in C: it allocates only
    # the output arrays and an O(n_nodes) workspace, where an explicit
    # np.argsort on the 160 M cited indices would need a further 1.3 GB
    # permutation array. The COO wrapper borrows src, dst and weights rather
    # than copying them, so the peak here is the 1.9 GB of inputs plus the
    # 1.3 GB of output.
    coo = sp.coo_matrix((weights, (dst, src)), shape=(n_nodes, n_nodes),
                        copy=False)
    M = coo.tocsr()
    del coo, weights

    # The stored weights are float32 values, exactly as the production engine
    # holds them, but they are widened to float64 once here instead of being
    # widened by scipy inside every matvec. That allocates 640 MB once rather
    # than 640 MB per iteration and leaves the arithmetic unchanged: the values
    # are the same float32 numbers either way.
    M.data = M.data.astype(np.float64)
    return M, indeg, outdeg, dangling_idx


def build_transition_csr_streaming(edges_path, n_nodes: int, log=None):
    """Build the transition matrix by streaming an edge file in CSR order.

    ``edges_path`` must be the parquet written by pipeline/01_build_graph.py,
    which is ordered by (dst_idx, src_idx), so its rows are already the nonzeros
    of the CSR in row-major order. Two streaming passes then build the matrix
    without ever holding the 160 M-row edge list and its permutation in memory:
    the first accumulates the degrees, the second fills the column indices.

    Returns the same tuple as :func:`build_transition_csr`.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(edges_path)
    n_edges = pf.metadata.num_rows
    outdeg = np.zeros(n_nodes, dtype=np.int64)
    indeg = np.zeros(n_nodes, dtype=np.int64)
    for batch in pf.iter_batches(batch_size=4_000_000,
                                 columns=["src_idx", "dst_idx"]):
        s = batch.column("src_idx").to_numpy(zero_copy_only=False)
        d = batch.column("dst_idx").to_numpy(zero_copy_only=False)
        outdeg += np.bincount(s, minlength=n_nodes)
        indeg += np.bincount(d, minlength=n_nodes)
        del batch, s, d
    if log is not None:
        log(f"  degrees accumulated over {n_edges:,} edges")

    indptr = np.zeros(n_nodes + 1, dtype=np.int64)
    np.cumsum(indeg, out=indptr[1:])
    if indptr[-1] <= np.iinfo(np.int32).max:
        indptr = indptr.astype(np.int32)
    dangling_idx = np.flatnonzero(outdeg == 0).astype(np.int32)

    indices = np.empty(n_edges, dtype=indptr.dtype)
    pos = 0
    last = -1
    for batch in pf.iter_batches(batch_size=4_000_000,
                                 columns=["src_idx", "dst_idx"]):
        k = batch.num_rows
        d = batch.column("dst_idx").to_numpy(zero_copy_only=False)
        # The file must be in cited-node order for the row structure above to
        # match the values written here.
        assert d[0] >= last and np.all(np.diff(d) >= 0), \
            "edges are not ordered by dst_idx"
        last = int(d[-1])
        indices[pos:pos + k] = batch.column("src_idx").to_numpy(zero_copy_only=False)
        pos += k
        del batch, d
    assert pos == n_edges, f"read {pos:,} of {n_edges:,} edges"
    del pf
    pa.default_memory_pool().release_unused()

    # 1 / outdegree, rounded to float32 as the production engine stores it, then
    # held as float64 so the matvec needs no per-iteration widening.
    inv = np.zeros(n_nodes, dtype=np.float32)
    nz = outdeg > 0
    inv[nz] = (1.0 / outdeg[nz]).astype(np.float32)
    data = inv.astype(np.float64)[indices]
    del inv, nz

    M = sp.csr_matrix((data, indices, indptr), shape=(n_nodes, n_nodes))
    if log is not None:
        log(f"  nnz {M.nnz:,}, dangling {len(dangling_idx):,}")
    return M, indeg, outdeg, dangling_idx


def pagerank(src: np.ndarray,
             dst: np.ndarray,
             n_nodes: int,
             damping: float = config.DAMPING,
             tol: float = config.TOL,
             max_iter: int = config.MAX_ITER,
             log=None) -> PageRankResult:
    """Solve PageRank on the edge list ``(src -> dst)`` over ``n_nodes`` nodes."""
    M, indeg, outdeg, dangling_idx = build_transition_csr(src, dst, n_nodes)
    return pagerank_from_csr(M, indeg, outdeg, dangling_idx,
                             damping=damping, tol=tol, max_iter=max_iter, log=log)


def pagerank_from_csr(M, indeg: np.ndarray, outdeg: np.ndarray,
                      dangling_idx: np.ndarray,
                      damping: float = config.DAMPING,
                      tol: float = config.TOL,
                      max_iter: int = config.MAX_ITER,
                      log=None) -> PageRankResult:
    """Power-iterate on a prebuilt transition matrix.

    Separated from :func:`pagerank` so that a damping sweep builds the CSR once.
    Building it for the 160 M-edge graph costs more time and more memory than
    the iteration itself.
    """
    n_nodes = M.shape[0]
    r = np.full(n_nodes, 1.0 / n_nodes, dtype=np.float64)
    history: list[float] = []
    delta = float("inf")
    it = 0
    t0 = time.time()
    for it in range(1, max_iter + 1):
        dangling_mass = float(r[dangling_idx].sum())
        r_new = (1.0 - damping) / n_nodes \
            + damping * (M.dot(r) + dangling_mass / n_nodes)
        delta = float(np.abs(r_new - r).sum())
        r = r_new
        history.append(delta)
        if log is not None and (it % 5 == 0 or delta < tol):
            log(f"    iter {it:3d}  delta {delta:.3e}")
        if delta < tol:
            break
    if log is not None:
        log(f"  converged in {it} iterations, delta {delta:.3e}, "
            f"mass {r.sum():.12f}, {time.time() - t0:.0f}s")
    return PageRankResult(
        scores=r,
        indegree=indeg,
        outdegree=outdeg,
        iterations=it,
        final_delta=delta,
        n_dangling=int(len(dangling_idx)),
        mass=float(r.sum()),
        damping=damping,
        tol=tol,
        converged=bool(delta < tol),
        delta_history=history,
    )


def pagerank_dense_reference(src, dst, n_nodes: int,
                             damping: float = config.DAMPING,
                             weight_dtype=np.float32) -> np.ndarray:
    """Exact PageRank by dense linear solve. For tests on small graphs only.

    Solves (I - d * G) r = (1 - d) / N * 1 where G carries both the link
    structure and the uniform dangling redistribution, so it is the closed-form
    answer to the same fixed point :func:`pagerank` iterates towards.

    ``weight_dtype`` rounds the link weights the way the production engine does
    before it stores them, so the comparison isolates the iteration from the
    documented float32 storage choice. Pass float64 for the unrounded answer.
    """
    src = np.asarray(src, dtype=np.int64)
    dst = np.asarray(dst, dtype=np.int64)
    outdeg = np.bincount(src, minlength=n_nodes).astype(np.float64)
    G = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    for s, t in zip(src, dst):
        G[t, s] += np.asarray(1.0 / outdeg[s], dtype=weight_dtype).astype(np.float64)
    G[:, outdeg == 0] = 1.0 / n_nodes
    A = np.eye(n_nodes) - damping * G
    b = np.full(n_nodes, (1.0 - damping) / n_nodes)
    r = np.linalg.solve(A, b)
    return r / r.sum()
