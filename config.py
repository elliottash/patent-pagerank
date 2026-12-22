"""Every path and constant the pipeline uses.

Paths are relative to this repository. Inputs pulled from BigQuery go to
``data/``; pipeline products go to ``data/pipeline/``; the public site's data
goes to ``site/data/`` and ``site/downloads/``. Set ``PATENT_PAGERANK_DATA`` to
keep the (large) data folder somewhere else.
"""

from __future__ import annotations

import os
from pathlib import Path

CODE = Path(__file__).resolve().parent
DATA_IN = Path(os.environ.get("PATENT_PAGERANK_DATA", CODE / "data"))
PIPELINE = DATA_IN / "pipeline"
CACHE = DATA_IN / "cache"
EXT = DATA_IN / "external"          # optional label crosswalks used by lib/names.py
SITE = Path(os.environ.get("PATENT_PAGERANK_SITE", CODE / "site"))

CITATIONS_CAT = DATA_IN / "citations_cat.parquet"   # citing, cited, category
PATENT_META = DATA_IN / "patent_meta.parquet"       # US publication metadata
TITLES = DATA_IN / "us_grant_titles.parquet"        # English titles of US grants

DUCKDB_TMP = Path(os.environ.get("DUCKDB_TMP", CACHE / "_duckdb_tmp"))

# Google Cloud project billed for the BigQuery extraction (stage 00).
BQ_PROJECT = os.environ.get("BQ_PROJECT")

# ------------------------------------------------------------- PageRank
DAMPING = 0.85
DAMPING_ALT = 0.50       # robustness run
TOL = 1e-6               # absolute L1 tolerance
MAX_ITER = 200
SEED = 20260918

# ---------------------------------------------- analysis sample (stage 04)
GRANT_YEAR_MIN = 1947            # first year US grants cite US grants
CALENDAR_MIN_PEERS = 1000        # grants in the same grant month
MINIMUM_CITED_FRACTION = 1 / 15  # share of that month's grants with >= 1 citation
PAGERANK_CV_MIN = 0.1            # coefficient of variation of PageRank that month

# ---------------------------------------- totals of the December 2026 build
# The extraction used for the paper (Google Patents Public Data, 2026) gives the
# totals below. A fresh extraction picks up newer grants, so stages 01 and 02
# print a warning instead of failing when the counts differ.
N_NODES = 12_017_632
N_EDGES = 159_988_382
N_DANGLING = 1_927_949
N_EDGES_APPLICANT = 100_186_326
N_EDGES_EXAMINER = 57_591_166
N_CITATION_ROWS = 353_362_974
N_ANALYSIS = 9_347_886

DUCKDB_MEMORY_LIMIT = os.environ.get("DUCKDB_MEMORY_LIMIT", "6GB")
DUCKDB_THREADS = int(os.environ.get("DUCKDB_THREADS", "4"))

# Kept for lib/ compatibility: downstream stages read the pipeline's own solve.
SCORES_SOURCE = "pipeline"
REPO_V2 = PIPELINE        # no stored comparison run in the public release


def scores_path(damping: float = DAMPING) -> Path:
    if damping == DAMPING:
        return PIPELINE / "pagerank.parquet"
    if damping == DAMPING_ALT:
        return PIPELINE / "pagerank_d050.parquet"
    raise ValueError(f"no run for damping={damping}")


def ensure_dirs() -> None:
    for p in (PIPELINE, CACHE, DUCKDB_TMP):
        p.mkdir(parents=True, exist_ok=True)


def check_total(name: str, got: int, expected: int) -> None:
    """Warn when a count differs from the paper's build (newer extraction)."""
    if got != expected:
        print(f"  NOTE: {name} = {got:,}; the paper's build had {expected:,}. "
              "Expected if the BigQuery extraction is newer.", flush=True)


def connect(memory_limit: str = DUCKDB_MEMORY_LIMIT,
            threads: int = DUCKDB_THREADS,
            preserve_order: bool = False):
    """DuckDB connection with memory, thread and spill limits applied."""
    import duckdb

    DUCKDB_TMP.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{memory_limit}'")
    con.execute(f"SET threads={threads}")
    con.execute(f"SET preserve_insertion_order={'true' if preserve_order else 'false'}")
    con.execute(f"SET temp_directory='{DUCKDB_TMP.as_posix()}'")
    return con
