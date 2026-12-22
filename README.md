# Patent PageRank

Code for **"Searching for Innovation: Understanding Patent Impact with Google's
PageRank Algorithm"** by David S. Abrams and Elliott Ash (working paper, 2026).

It builds the US patent citation graph from Google Patents Public Data,
computes PageRank for every patent, and produces the scores the paper reports
for 9,347,886 US utility patents granted from 1947 to 2025.

**Browse and download the scores:** <https://elliottash.com/patents/>

## What the scores are

| Column | Meaning |
| --- | --- |
| `pagerank` | PageRank on the full US citation graph (about 12.0 million US grants, 160 million citations; damping 0.85; dangling mass spread uniformly) |
| `R_p` | PageRank z-scored among patents granted in the same calendar month |
| `R_c` | Forward citations z-scored the same way |
| `pr_age_adj` | PageRank divided by the mean PageRank of the same filing year |
| `pr_age_tech_adj` | PageRank divided by the mean PageRank of the same filing year and CPC section (empty when the cell has fewer than 20 patents); the paper's preferred measure |

Examiner and applicant citations are pooled. Patents granted before 1947,
non-utility documents and the newest grants stay in the graph (they pass and
receive PageRank) but are not ranked. The sample rule is in
`pipeline/04_scores.py`.

## Pipeline

| Stage | Reads | Writes |
| --- | --- | --- |
| `pipeline/00_extract.py` | BigQuery `patents-public-data.patents.publications` | `data/citations_cat.parquet`, `data/patent_meta.parquet`, `data/us_grant_titles.parquet` |
| `pipeline/01_build_graph.py` | citations | `data/pipeline/nodes.parquet`, `edges.parquet` (US grants only) |
| `pipeline/02_pagerank.py` | graph | `data/pipeline/pagerank.parquet` (d = 0.85) and `pagerank_d050.parquet` (d = 0.5) |
| `pipeline/03_metadata.py` | scores, metadata | `data/pipeline/patents.parquet` |
| `pipeline/04_scores.py` | `patents.parquet` | `data/pipeline/scores.parquet`: the analysis sample with R(p), R(c) and the age adjustments |
| `pipeline/05_site_data.py` | scores, titles | `site/data/` and `site/downloads/` (the files on the website) |

`lib/` holds the graph builder, the PageRank solver (sparse power iteration,
absolute L1 tolerance 1e-6) and the age adjustments; `config.py` holds every
path and constant.

## Running it

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
pytest -q tests                      # 96 fixture tests, a few seconds

gcloud auth application-default login
export BQ_PROJECT=your-gcp-project
python pipeline/00_extract.py --dataset your_dataset   # ~60 GB scanned
python pipeline/01_build_graph.py
python pipeline/02_pagerank.py
python pipeline/03_metadata.py
python pipeline/04_scores.py
python pipeline/05_site_data.py
```

Stages 01 to 04 run in DuckDB and NumPy and were written to stay within about
6 GB of memory; PageRank converges in 29 iterations at d = 0.85. Set
`PATENT_PAGERANK_DATA` to keep the data folder elsewhere and
`DUCKDB_MEMORY_LIMIT` / `DUCKDB_THREADS` to change the DuckDB limits.

Google keeps adding publications to the public table, so a fresh extraction is
slightly larger than the paper's build. The stages print a note when a count
differs from the paper's (see `config.py`) and carry on.

## Citing

> Abrams, David S., and Elliott Ash. "Searching for Innovation: Understanding
> Patent Impact with Google's PageRank Algorithm." Working paper, 2026.

## License

Code: MIT (see `LICENSE`). Scores: CC BY 4.0. Patent data: Google Patents
Public Data, CC BY 4.0.
